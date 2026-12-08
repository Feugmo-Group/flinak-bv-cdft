"""3D alloy-side transport with grain boundaries (plan P3.1-P3.3).

In the inner/outer model the double layer and the melt are laterally uniform on
the grain scale; what is three-dimensional is the alloy: Cr diffuses to the
dissolving surface through the lattice and, much faster, along grain
boundaries (Chan 2024: D_GB / D_lat ~ 1e4). This module solves

    dc/dt = div( D(r) grad c ),   D(r) = D_lat + (D_GB - D_lat) g(r),

for the Cr concentration c(x, z, y) in a slab periodic in x and z, with y the
depth below the surface (geometric grid). At y = 0 each surface cell loses Cr
at the local dissolution rate r(theta, t), theta = c(x, z, 0) / c0; c = c0 deep
inside. g(r) in [0, 1] is the grain-boundary indicator (``microstructure``).

Discretisation: finite volumes, harmonic-mean face diffusivities (so a
boundary is a fast path only along itself), implicit Euler on log-spaced time
steps with Newton-GMRES (matrix-free; ~1e5 unknowns). Mass is conserved to
solver tolerance.
"""

from typing import Callable, NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx
import numpy as np

from ionax.bvddft.outer1d import outer_grid


class Slab3D(eqx.Module):
    dx: float = eqx.field(static=True)       # cm, lateral spacing (x and z)
    nx: int = eqx.field(static=True)
    nz: int = eqx.field(static=True)
    y: jnp.ndarray                            # (ny,) depth nodes [cm], y[0] = 0
    wy: jnp.ndarray                           # (ny,) control-volume thickness
    hy: jnp.ndarray                           # (ny-1,) spacings


def slab(Lx, nx, Ly, dy0, growth=1.1, nz=None):
    """Lateral size Lx [cm] with nx cells (square, nz = nx by default); depth Ly with first spacing dy0."""
    g = outer_grid(Ly, dy0, growth)
    return Slab3D(dx=float(Lx / nx), nx=int(nx), nz=int(nz or nx), y=g.x, wy=g.w, hy=g.h)


def _hmean(a, b):
    return 2.0 * a * b / jnp.maximum(a + b, 1e-300)


class AlloySlab(eqx.Module):
    slab: Slab3D
    D: jnp.ndarray         # (nx, nz, ny) cm^2/s
    c0: jnp.ndarray        # mol/cm^3

    def divflux(self, c, surf_rate):
        """Net inflow per volume (mol cm^-3 s^-1); surf_rate (nx, nz) leaves at y = 0."""
        s, D = self.slab, self.D
        out = jnp.zeros_like(c)
        for axis in (0, 1):   # periodic lateral directions
            Dp = _hmean(D, jnp.roll(D, -1, axis))
            F = -Dp * (jnp.roll(c, -1, axis) - c) / s.dx          # flux to +axis across the + face
            out = out - (F - jnp.roll(F, 1, axis)) / s.dx
        Dy = _hmean(D[:, :, 1:], D[:, :, :-1])
        Fy = -Dy * (c[:, :, 1:] - c[:, :, :-1]) / s.hy            # flux to +y
        Fy = jnp.concatenate([-surf_rate[:, :, None], Fy, jnp.zeros_like(surf_rate)[:, :, None]], axis=2)
        out = out - (Fy[:, :, 1:] - Fy[:, :, :-1]) / s.wy
        return out.at[:, :, -1].set(0.0)                           # c = c0 held deep inside


    def diag_conductance(self):
        """Diagonal of -d(divflux)/dc from diffusion (per volume), for Jacobi preconditioning."""
        s, D = self.slab, self.D
        d = jnp.zeros_like(D)
        for axis in (0, 1):
            d = d + (_hmean(D, jnp.roll(D, -1, axis)) + _hmean(D, jnp.roll(D, 1, axis))) / s.dx**2
        Dy = _hmean(D[:, :, 1:], D[:, :, :-1]) / s.hy
        up = jnp.concatenate([jnp.zeros_like(D[:, :, :1]), Dy], axis=2)     # face above (towards y = 0)
        dn = jnp.concatenate([Dy, jnp.zeros_like(D[:, :, :1])], axis=2)     # face below
        return d + (up + dn) / s.wy


class Result3D(NamedTuple):
    t: np.ndarray            # (T,)
    rate_mean: np.ndarray    # (T,) mean surface dissolution rate [mol cm^-2 s^-1]
    theta: np.ndarray        # (T, nx, nz) surface activity
    c: np.ndarray            # (nx, nz, ny) final field
    removed: np.ndarray      # (T,) cumulative Cr removed [mol/cm^2] (from the rates)
    inventory_loss: np.ndarray   # (T,) c0 * volume - sum c dV [mol/cm^2] (mass check)


def integrate(model: AlloySlab, rate_fn: Callable, t_end, n_steps=300, t_first=1e-3,
              newton_iters=6, gmres_tol=1e-11):
    """Implicit Euler on log-spaced steps. rate_fn(theta (nx,nz), t) -> mol cm^-2 s^-1.

    The Newton systems are left-preconditioned with their diagonal (1/dt plus the
    diffusive face conductances plus the surface-rate derivative). Without it GMRES
    stalls at high D_GB/D_lat contrast and large late steps (condition number
    ~1e9), and mass is then no longer conserved (plan P3.3: 31 % at 1e4).
    """
    cond = model.diag_conductance()
    s = model.slab
    ts = np.concatenate([[0.0], np.geomspace(t_first, t_end, n_steps)])
    c = model.c0 * jnp.ones((s.nx, s.nz, s.y.shape[0]))
    vol = s.dx * s.dx * s.wy[None, None, :]
    area = s.nx * s.nz * s.dx * s.dx
    total0 = float(jnp.sum(c * vol))

    def residual(cn, cprev, dt, t):
        r = rate_fn(cn[:, :, 0] / model.c0, t)
        return (cn - cprev) / dt - model.divflux(cn, r)

    @jax.jit
    def step(cprev, dt, t):
        def body(_, cn):
            F = residual(cn, cprev, dt, t)
            # surface-rate derivative (local, diagonal) added to the y = 0 cells
            drdc = jax.jvp(lambda u: rate_fn(u[:, :, 0] / model.c0, t), (cn,), (jnp.ones_like(cn),))[1]
            diag = 1.0 / dt + cond
            diag = diag.at[:, :, 0].add(drdc / s.wy[0])
            diag = diag.at[:, :, -1].set(1.0 / dt)
            op = lx.FunctionLinearOperator(
                lambda v: jax.jvp(lambda u: residual(u, cprev, dt, t), (cn,), (v,))[1] / diag,
                jax.ShapeDtypeStruct(cn.shape, cn.dtype))
            dc = lx.linear_solve(op, -F / diag, lx.GMRES(rtol=gmres_tol, atol=1e-30, restart=60,
                                                         max_steps=1200), throw=False).value
            return cn + dc
        cn = jax.lax.fori_loop(0, newton_iters, body, cprev)
        r = rate_fn(cn[:, :, 0] / model.c0, t)
        return cn, jnp.mean(r), cn[:, :, 0] / model.c0

    rates, thetas, removed, loss = [0.0], [np.ones((s.nx, s.nz))], [0.0], [0.0]
    for k in range(1, len(ts)):
        dt = ts[k] - ts[k - 1]
        c, rm, th = step(c, jnp.asarray(dt), jnp.asarray(ts[k]))
        rates.append(float(rm))
        thetas.append(np.asarray(th))
        removed.append(removed[-1] + float(rm) * dt)              # implicit Euler: rate at t_k
        loss.append((total0 - float(jnp.sum(c * vol))) / area)
    return Result3D(t=ts, rate_mean=np.array(rates), theta=np.array(thetas), c=np.asarray(c),
                    removed=np.array(removed), inventory_loss=np.array(loss))
