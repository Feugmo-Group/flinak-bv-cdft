"""Nonlinear Poisson-Boltzmann solve for psi = e phi / kT on a Grid1D.

With the excess and reaction-diffusion chemical potentials frozen, each
species density is rho_i = exp(lnb_i - Z_i psi) (zero inside its hard wall),
and psi solves  psi'' = -4 pi lB sum_i Z_i rho_i  with psi(0) = psi0,
psi(L) = 0. Newton's method with the tridiagonal Jacobian, a max-step limiter
and the stopping rules of examples/yuliu2020/tutorial_yuliu2020.py.
"""

import jax
import jax.numpy as jnp
import numpy as np

from ionax.bvddft.functional1d import RHO_CAP
from ionax.bvddft.grid1d import Grid1D

EXP_LO = -80.0
LN_CAP = float(np.log(RHO_CAP))


def wall_masks(sigma, grid: Grid1D):
    """(S, N) bool: True inside species i's hard wall, z < sigma_i / 2."""
    z = np.asarray(grid.z)
    return jnp.asarray(z[None, :] < 0.5 * np.asarray(sigma)[:, None] - 1e-12)


def densities(lnb, Z, psi, walls, ln_cap=LN_CAP):
    """rho_i = exp(clip(lnb_i - Z_i psi)), zero in walls; also the uncapped mask."""
    arg = lnb - Z[:, None] * psi[None, :]
    rho = jnp.where(walls, 0.0, jnp.exp(jnp.clip(arg, EXP_LO, ln_cap)))
    return rho, arg < ln_cap


def newton_pb(psi, lnb, Z, walls, lB, psi0, grid: Grid1D,
              itmax=80, tol=1e-9, dmax=4.0, ln_cap=LN_CAP):
    """Solve for psi given log-prefactors lnb (S, N). Returns psi (N,)."""
    C = 4.0 * jnp.pi * lB
    psi = psi.at[0].set(psi0).at[-1].set(0.0)
    dl = grid.cl.at[0].set(0.0)
    du = grid.cu.at[-1].set(0.0)

    def step(psi):
        rho, free = densities(lnb, Z, psi, walls, ln_cap)
        S = C * jnp.sum(Z[:, None] * rho, axis=0)
        F = grid.cl * psi[:-2] + grid.cd * psi[1:-1] + grid.cu * psi[2:] + S[1:-1]
        dS = -C * jnp.sum((Z**2)[:, None] * rho * free, axis=0)[1:-1]
        return jax.lax.linalg.tridiagonal_solve(dl, grid.cd + dS, du, -F[:, None])[:, 0]

    def cond(c):
        it, _, done = c
        return (it < itmax) & (~done)

    def body(c):
        it, psi, _ = c
        dpsi = step(psi)
        mx = jnp.max(jnp.abs(dpsi))
        finite = jnp.isfinite(mx)
        fac = jnp.where(mx > 0, jnp.minimum(1.0, dmax / jnp.where(mx > 0, mx, 1.0)), 1.0)
        new = psi.at[1:-1].add(jnp.where(finite, fac * dpsi, 0.0))
        return it + 1, new, (~finite) | (mx < tol)

    _, psi, _ = jax.lax.while_loop(cond, body, (0, psi, False))
    return psi
