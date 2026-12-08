"""Exact steady reaction-diffusion sub-solve for the reacting species (Liu 2020).

Write the reacting density as rho = A(z) u(z), where
A = rho_b exp(-Z psi - beta dmu_ex) is the equilibrium response. With a
reaction uniform over the zone z_lo <= z <= z_lo + Delta and zero flux into
the wall, the steady transport equation integrates exactly to

    u(z) = 1 + f^R G(z),   G(z) = int_z^L m(z') / (D A(z')) dz',
    m(z) = clip(z - z_lo, 0, Delta),

so beta*mu_rd = ln u (the paper's Eq. 8 double integral, without dividing by
a vanishing density). The zone average rho_CG = a + f^R b, with
a = <A>_zone and b = <A G>_zone, closes the linear rate law
f^R = k_a rho0 - k_c rho_CG:

    rho_CG = (a + k_a rho0 b) / (1 + k_c b).

Zone averages use the trapezoid rule over the zone's own nodes, as in
examples/yuliu2020/tutorial_yuliu2020.py.
"""

import equinox as eqx
import jax.numpy as jnp
import numpy as np

from ionax.bvddft.grid1d import Grid1D

LNU_LO, LNU_HI = -34.0, 80.0


class ReactionZone(eqx.Module):
    m: jnp.ndarray          # (N,) clip(z - z_lo, 0, Delta)
    wz: jnp.ndarray         # (N,) zone trapezoid weights, zero outside the zone
    zone_len: jnp.ndarray   # span of the zone nodes [nm]
    Delta: jnp.ndarray      # nominal zone width [nm]
    wall: jnp.ndarray       # (N,) bool, inside the reacting species' wall

    def __init__(self, sigma_r, grid: Grid1D, Delta=None, offset=0.0):
        """Zone sigma_r/2 + offset <= z <= sigma_r/2 + offset + Delta (Delta defaults to sigma_r).
        offset > 0 moves the reaction plane off contact, e.g. to the first solvation shell."""
        z = np.asarray(grid.z)
        Delta = sigma_r if Delta is None else Delta
        z_lo = 0.5 * sigma_r + offset
        z_hi = z_lo + Delta
        sel = (z >= z_lo - 1e-12) & (z <= z_hi + 1e-12)
        zz = z[sel]
        w = np.zeros_like(zz)
        w[1:-1] = 0.5 * (zz[2:] - zz[:-2])
        w[0] = 0.5 * (zz[1] - zz[0])
        w[-1] = 0.5 * (zz[-1] - zz[-2])
        wz = np.zeros_like(z)
        wz[sel] = w
        self.m = jnp.asarray(np.clip(z - z_lo, 0.0, Delta))   # (offset zones: used by inner tables only)
        self.wz = jnp.asarray(wz)
        self.zone_len = jnp.asarray(zz[-1] - zz[0])
        self.Delta = jnp.asarray(float(Delta))
        self.wall = jnp.asarray(z < 0.5 * sigma_r - 1e-12)

    def average(self, f):
        return jnp.sum(self.wz * f) / self.zone_len


def reverse_cumtrapz(g, z):
    """G(z_j) = int_{z_j}^{L} g dz' (trapezoid), G(L) = 0."""
    seg = 0.5 * (g[1:] + g[:-1]) * (z[1:] - z[:-1])
    return jnp.concatenate([jnp.cumsum(seg[::-1])[::-1], jnp.zeros(1)])


def slotboom(A, D, k_a, k_c, rho0, zone: ReactionZone, grid: Grid1D):
    """Returns (lnu (N,), J [nm^-2 s^-1], rho_CG [nm^-3])."""
    g = jnp.where(zone.wall, 0.0, zone.m / (D * jnp.maximum(A, 1e-30)))
    G = reverse_cumtrapz(g, grid.z)
    a = zone.average(A)
    b = zone.average(A * G)
    rho_CG = (a + k_a * rho0 * b) / (1.0 + k_c * b)
    fR = k_a * rho0 - k_c * rho_CG
    u = jnp.maximum(1.0 + fR * G, jnp.exp(LNU_LO))
    lnu = jnp.clip(jnp.log(u), LNU_LO, LNU_HI)
    return lnu, fR * zone.Delta, rho_CG


def mu_rd_direct(rho, D, fR, zone: ReactionZone, grid: Grid1D):
    """Paper Eq. 8 evaluated literally on a density profile (diagnostic)."""
    g = jnp.where(zone.wall, 0.0, fR * zone.m / (D * jnp.maximum(rho, 1e-30)))
    return reverse_cumtrapz(g, grid.z)
