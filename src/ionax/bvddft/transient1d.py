"""Time-dependent reaction-diffusion DDFT on a Grid1D (BV-DDFT dynamics).

For each species i,

    d rho_i/dt = -d/dz F_i + s_i(z, t),
    F_i = -D_i rho_i d/dz (ln rho_i + v_i),   v_i = Z_i psi + beta dmu_ex_i[rho],

with psi from Poisson's equation, psi'' = -4 pi lB sum_i Z_i rho_i, psi(0) = U/VT,
psi(L) = 0, solved at every right-hand-side evaluation. The excess part dmu_ex
is the same FMT + MSA functional as the steady solver.

Discretisation: vertex-centred finite volumes on the grid nodes (control
volume = trapezoid weight w_j) with Scharfetter-Gummel face fluxes

    F_{j+1/2} = (D/h) [ B(dv) rho_j - B(-dv) rho_{j+1} ],  dv = v_{j+1} - v_j,

which vanish exactly for rho ~ exp(-v). Faces touching a species' hard wall
(z < sigma_i/2) carry no flux. By default the reservoir node z = L is held at
its initial (bulk) density; with ``closed=True`` the last face carries no flux
either, so sum_j w_j rho_j changes only through the reaction (a mass-balance
check). The electrode reaction of the reacting species is the steady model's
zone-averaged rate law f^R = k_a rho0 - k_c rho_CG(t), spread over the zone so
that sum_j w_j s_j = f^R Delta exactly; J(t) = f^R Delta is the areal
reaction flux and i = n e J the current (anodic positive).

The long-time limit is the steady state of ``steady.solve_steady`` on the same
grid, up to the difference between the SG and Slotboom-trapezoid quadratures.
"""

from typing import NamedTuple

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp

from ionax.bvddft import units
from ionax.bvddft.steady import SteadyModel
from ionax.numerics.linear_solvers import bernoulli


class Trajectory(NamedTuple):
    t: jnp.ndarray       # (T,) s
    rho: jnp.ndarray     # (T, S, N) nm^-3
    J: jnp.ndarray       # (T,) nm^-2 s^-1
    i: jnp.ndarray       # (T,) A/cm^2
    stats: dict


def poisson_linear(rho, Z, lB, psi0, grid):
    """psi'' = -4 pi lB sum Z rho with psi(0) = psi0, psi(L) = 0."""
    C = 4.0 * jnp.pi * lB
    q = C * jnp.sum(Z[:, None] * rho, axis=0)[1:-1]
    rhs = (-q).at[0].add(-grid.cl[0] * psi0)
    dl = grid.cl.at[0].set(0.0)
    du = grid.cu.at[-1].set(0.0)
    inner = jax.lax.linalg.tridiagonal_solve(dl, grid.cd, du, rhs[:, None])[:, 0]
    return jnp.concatenate([jnp.array([psi0]), inner, jnp.zeros(1)])


class TransientModel(eqx.Module):
    steady: SteadyModel
    face_open: jnp.ndarray   # (S, N-1) False if a face touches the species' wall
    fixed: jnp.ndarray       # (S, N) True where rho is held (wall, reservoir)
    src_shape: jnp.ndarray   # (N,) zone source per unit f^R, sum w * src = Delta

    def __init__(self, steady: SteadyModel, closed=False):
        self.steady = steady
        walls = steady.walls
        face_open = ~(walls[:, :-1] | walls[:, 1:])
        if closed:
            self.face_open = face_open.at[:, -1].set(False)
            self.fixed = walls
        else:
            self.face_open = face_open
            self.fixed = walls.at[:, -1].set(True)
        zone, w = steady.zone, steady.grid.w
        self.src_shape = zone.wz * (zone.Delta / zone.zone_len) / w

    def reaction(self, rho, law, eta):
        m = self.steady
        k_a, k_c = law.rates(eta, m.el.VT)
        rho_CG = m.zone.average(rho[m.reacting])
        return k_a * law.rho0 - k_c * rho_CG

    def rhs(self, rho, U, law, eta):
        m = self.steady
        el, g = m.el, m.grid
        psi = poisson_linear(rho, el.Z, el.lB, U / el.VT, g)
        v = el.Z[:, None] * psi[None, :] + m.functional(rho, el, g)
        dv = v[:, 1:] - v[:, :-1]
        h = g.z[1:] - g.z[:-1]
        F = (el.D[:, None] / h[None, :]) * (bernoulli(dv) * rho[:, :-1]
                                            - bernoulli(-dv) * rho[:, 1:])
        F = jnp.where(self.face_open, F, 0.0)
        Fpad = jnp.pad(F, ((0, 0), (1, 1)))
        drho = -(Fpad[:, 1:] - Fpad[:, :-1]) / g.w[None, :]
        fR = self.reaction(rho, law, eta)
        drho = drho.at[m.reacting].add(fR * self.src_shape)
        return jnp.where(self.fixed, 0.0, drho)

    def current(self, rho, law, eta):
        J = self.reaction(rho, law, eta) * self.steady.zone.Delta
        return J, units.flux_to_A_cm2(J, self.steady.n_elec)


def integrate(model: TransientModel, rho_init, U, law, t_end, ts, eta=0.0,
              rtol=1e-6, atol=1e-9, t_scale=None, rho_floor=1e-6, max_steps=100_000,
              solver=None, throw=True):
    """Integrate from rho_init (S, N) to t_end [s]; saves at times ts [s].

    The ODE is solved in scaled variables y = rho / rho_scale with
    rho_scale = max(rho_init, rho_floor * rho_b) and time in units of t_scale
    (default L^2 / max D). Densities span ~1e-6 to 1e2 nm^-3 near a charged
    wall, so without scaling no single absolute tolerance works and the
    implicit solver's Newton iteration stalls on round-off. rtol/atol apply to y.

    Default solver: L-stable ESDIRK Kvaerno5 with a PID controller and a dense
    Jacobian (fine in 1D, where S*N is a few thousand at most).
    """
    m = model.steady
    U = jnp.asarray(U, dtype=jnp.float64)
    eta = jnp.asarray(eta, dtype=jnp.float64)
    if t_scale is None:
        t_scale = float(m.grid.L) ** 2 / float(jnp.max(m.el.D))
    scale = jnp.maximum(rho_init, rho_floor * m.el.rho_b[:, None])

    def vf(s, y, args):
        return t_scale * model.rhs(y * scale, U, law, eta) / scale

    solver = diffrax.Kvaerno5() if solver is None else solver
    t1 = float(t_end) / t_scale
    save = jnp.clip(jnp.asarray(ts, dtype=jnp.float64) / t_scale, 0.0, t1)
    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(vf), solver, t0=0.0, t1=t1, dt0=1e-6,
        y0=rho_init / scale, saveat=diffrax.SaveAt(ts=save),
        stepsize_controller=diffrax.PIDController(rtol=rtol, atol=atol),
        max_steps=max_steps, throw=throw)
    rho = sol.ys * scale
    J, i = jax.vmap(lambda r: model.current(r, law, eta))(rho)
    return Trajectory(t=sol.ts * t_scale, rho=rho, J=J, i=i,
                      stats={**sol.stats, "result": sol.result})
