"""Outer region of the inner/outer BV-DDFT model (plan P2.4): trace-ion diffusion.

Beyond the ~nm double layer, the reaction products (Cr2+, Cr3+, Ni2+) are
<= 0.05 M traces in a 49 M melt, so they diffuse ideally with constant D in an
electroneutral background (P2.4 design). For each trace species i:

    dc_i/dt = D_i d2c_i/dx2,   0 < x < L,
    -D_i dc_i/dx |_{x=0} = N_i(t, c(0, t))   (production flux into the melt),
    c_i(L, t) = c_i,bulk.

x is the distance from the electrode; the double layer is a boundary condition
(inner solution) at x = 0. Units: x [cm], t [s], c [mol/cm^3], D [cm^2/s],
N [mol cm^-2 s^-1]; current i = n F N [A/cm^2].

Discretisation: vertex-centred finite volumes on a geometric grid (first cell
~0.1 um, which resolves the first ms), with half a control volume at x = 0
carrying the boundary flux. Time integration: diffrax Kvaerno5 in scaled
variables c / c_scale, with a dense Jacobian (a few hundred unknowns).
"""

from typing import Callable, NamedTuple

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

FARADAY = 96485.33212


class OuterGrid(eqx.Module):
    x: jnp.ndarray   # (N,) node positions [cm], x[0] = 0
    w: jnp.ndarray   # (N,) control-volume lengths [cm]
    h: jnp.ndarray   # (N-1,) node spacings [cm]


def outer_grid(L=1.0, dx0=1e-5, growth=1.1):
    """Geometric grid from the electrode: first spacing dx0 [cm], ratio ``growth``."""
    xs, h = [0.0], dx0
    while xs[-1] + h < L:
        xs.append(xs[-1] + h)
        h *= growth
    if L - xs[-1] < 0.5 * (xs[-1] - xs[-2]):
        xs.pop()
    xs.append(L)
    x = np.array(xs)
    hh = np.diff(x)
    w = np.zeros_like(x)
    w[0] = 0.5 * hh[0]
    w[1:-1] = 0.5 * (hh[:-1] + hh[1:])
    w[-1] = 0.5 * hh[-1]
    f = lambda a: jnp.asarray(a, dtype=jnp.float64)
    return OuterGrid(x=f(x), w=f(w), h=f(hh))


def levich_layer(D, nu, rpm):
    """Nernst diffusion-layer thickness of a rotating disc [cm] (Levich):
    delta = 1.61 D^{1/3} nu^{1/6} omega^{-1/2}, omega = 2 pi rpm / 60.
    D [cm^2/s] of the species, nu [cm^2/s] kinematic viscosity of the solution.
    The limiting current n F D c / delta is then the Levich current
    0.620 n F D^{2/3} omega^{1/2} nu^{-1/6} c."""
    omega = 2.0 * np.pi * rpm / 60.0
    return 1.61 * D ** (1.0 / 3.0) * nu ** (1.0 / 6.0) * omega ** -0.5


def rde_grid(D, nu, rpm, n_min=100, growth=1.02):
    """Outer grid for a rotating disc: the domain is the diffusion layer of thickness
    levich_layer(D, nu, rpm), with the bulk held at its far end (as for any outer grid).
    For several species pass the largest D (the thickest layer); the stagnant-film
    model then slightly underestimates the faster species' transport."""
    L = float(levich_layer(D, nu, rpm))
    dx0 = L * (growth - 1.0) / (growth ** n_min - 1.0)
    return outer_grid(L, dx0, growth)


class OuterTrajectory(NamedTuple):
    t: jnp.ndarray        # (T,)
    c: jnp.ndarray        # (T, S, N)
    c_surf: jnp.ndarray   # (T, S)
    flux: jnp.ndarray     # (T, S) production fluxes N_i at x = 0
    stats: dict


class OuterModel(eqx.Module):
    grid: OuterGrid
    D: jnp.ndarray        # (S,) cm^2/s
    c_bulk: jnp.ndarray   # (S,) mol/cm^3

    def rhs(self, t, c, flux_fn, args):
        """dc/dt (S, N). flux_fn(t, c_surf, args) -> production fluxes N (S,)."""
        g = self.grid
        F = -self.D[:, None] * (c[:, 1:] - c[:, :-1]) / g.h[None, :]   # diffusive flux, +x
        N0 = flux_fn(t, c[:, 0], args)
        Fpad = jnp.concatenate([N0[:, None], F, jnp.zeros_like(N0)[:, None]], axis=1)
        dc = -(Fpad[:, 1:] - Fpad[:, :-1]) / g.w[None, :]
        return dc.at[:, -1].set(0.0)                                   # bulk held at x = L


def integrate_outer(model: OuterModel, flux_fn: Callable, args, t_end, ts, c_init=None,
                    rtol=1e-6, atol=1e-9, c_floor=1e-12, max_steps=200_000, dt0=1e-6,
                    solver=None, throw=True, adjoint=None):
    """Integrate the outer diffusion problem; saves at ts [s] (0 <= ts <= t_end).

    Solved in y = c / c_scale with c_scale = max(c_init, c_floor) per node, so a
    single atol is meaningful for species spanning many decades.
    adjoint: diffrax adjoint; use diffrax.ForwardMode() for forward-mode Jacobians
    (e.g. Levenberg-Marquardt fits with few parameters).
    """
    c0 = model.c_bulk[:, None] * jnp.ones((1, model.grid.x.shape[0])) if c_init is None else c_init
    scale = jnp.maximum(c0, c_floor)

    def vf(t, y, a):
        return model.rhs(t, y * scale, flux_fn, a) / scale

    solver = diffrax.Kvaerno5() if solver is None else solver
    save = jnp.clip(jnp.asarray(ts, dtype=jnp.float64), 0.0, float(t_end))
    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(vf), solver, t0=0.0, t1=float(t_end), dt0=dt0, y0=c0 / scale,
        args=args, saveat=diffrax.SaveAt(ts=save),
        stepsize_controller=diffrax.PIDController(rtol=rtol, atol=atol),
        max_steps=max_steps, throw=throw,
        **({} if adjoint is None else {"adjoint": adjoint}))
    c = sol.ys * scale
    flux = jax.vmap(lambda tt, cc: flux_fn(tt, cc[:, 0], args))(sol.ts, c)
    return OuterTrajectory(t=sol.ts, c=c, c_surf=c[:, :, 0], flux=flux,
                           stats={**sol.stats, "result": sol.result})
