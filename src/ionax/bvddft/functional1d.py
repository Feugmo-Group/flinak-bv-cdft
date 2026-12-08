"""Excess chemical potential of a planar multi-species primitive-model fluid.

beta mu_ex_i(z) - beta mu_ex_i(bulk) = [FMT hard spheres] + [MSA correlations].
The mean-field Coulomb term is left to the Poisson equation.

FMT: fmt="none" drops the hard-sphere term (point ions: the Poisson-Boltzmann /
PNP steady limit, keeping only the hard-wall exclusion z >= sigma_i/2).
Otherwise Rosenfeld (default, as in Liu 2020) or White Bear (fmt="whitebear",
Roth et al. 2002; BMCSL in the bulk, used by Frischknecht 2014 for molten
salts), with planar weights. White Bear derivatives come from automatic
differentiation of the free-energy density. It is evaluated nonlocally on
the uniform auxiliary grid covering the fine region, and in its uniform
(scaled-particle) limit on the coarse region; the two are blended linearly
over the last ``blend_width`` of the fine region (Liu 2020 scheme). On a
fully uniform grid the nonlocal form is used everywhere except that blend.

MSA, two options:
  * msa="local" (Liu 2020): the simplified multi-component MSA
      Gamma^2 = pi lB sum_i rho_i Z_i^2 / (1 + Gamma sigma_i)^2,
      beta mu_i = -Z_i^2 lB Gamma / (1 + Gamma sigma_i),
    evaluated locally and bulk-subtracted (no unequal-size eta term). It
    diverges at molten-salt coupling (plan P2.3 probe).
  * msa="nonlocal" (Frischknecht, Halligan & Parks 2014, Eqs. A10-A12): the
    bulk-referenced quadratic functional
      beta mu_a^EC(z) = - sum_b int dz' cbar_ab(z - z') [rho_b(z') - rho_b^bulk],
    with the planar Waisman-Lebowitz kernels of ionax.cdft.msa_nonlocal
    (pairwise-additive d_ab for unequal sizes). Evaluated on the fine region
    (the reservoir side has drho = 0) and tapered with the FMT blend.

All numerics (kernels, convolutions, clips) follow
examples/yuliu2020/tutorial_yuliu2020.py so that the port can be checked
to round-off.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from ionax.bvddft.grid1d import Grid1D
from ionax.cdft.msa_nonlocal import build_planar_kernels_np
from ionax.bvddft.params import Electrolyte

RHO_CAP = 1200.0             # nm^-3, cap before the functional is evaluated
DMU_LO, DMU_HI = -30.0, 60.0  # clip on the returned excess mu [kT]
N3_MAX = 0.999
MSA_MAXIT, MSA_TOL = 80, 1e-12

_KEYS = ("w0", "w1", "w2", "w3", "wV1", "wV2")


def planar_kernels(R, dz, nh=None):
    """Rosenfeld planar weights for radius R [nm] sampled at spacing dz.

    Returns an array (6, 2 nh + 1) in the order w0, w1, w2, w3, wV1, wV2.
    nh defaults to ceil(R/dz) + 1; a larger nh zero-pads symmetrically.
    """
    nh_min = int(np.ceil(R / dz)) + 1
    nh = nh_min if nh is None else nh
    zk = np.arange(-nh, nh + 1) * dz
    ins = np.abs(zk) <= R + 1e-12
    w3 = np.where(ins, np.pi * np.maximum(R**2 - zk**2, 0.0), 0.0)
    w2 = np.where(ins, 2.0 * np.pi * R, 0.0)
    w1 = np.where(ins, 0.5, 0.0)
    w0 = np.where(ins, 0.5 / R, 0.0)
    wV2 = np.where(ins, -2.0 * np.pi * zk, 0.0)
    wV1 = wV2 / (4.0 * np.pi * R)
    return np.stack([w0, w1, w2, w3, wV1, wV2])


def rosenfeld_derivs(n):
    """dPhi/dn_alpha for the Rosenfeld functional; n is (6, ...) in _KEYS order."""
    n0, n1, n2, n3, nV1, nV2 = n
    om = 1.0 - jnp.clip(n3, 0.0, N3_MAX)
    d0 = -jnp.log(om)
    d1 = n2 / om
    d2 = n1 / om + (n2**2 - nV2**2) / (8.0 * jnp.pi * om**2)
    d3 = (n0 / om + (n1 * n2 - nV1 * nV2) / om**2
          + (n2**3 - 3.0 * n2 * nV2**2) / (12.0 * jnp.pi * om**3))
    dV1 = -nV2 / om
    dV2 = -nV1 / om - n2 * nV2 / (4.0 * jnp.pi * om**2)
    return jnp.stack([d0, d1, d2, d3, dV1, dV2])


def _wb_f3(n3):
    """[n3 + (1 - n3)^2 ln(1 - n3)] / n3^2, with its series below n3 = 1e-2 (finite at 0)."""
    small = n3 < 1e-2
    x = jnp.where(small, 0.5, n3)
    exact = (x + (1.0 - x) ** 2 * jnp.log1p(-x)) / x**2
    series = 1.5 - n3 / 3.0 - n3**2 / 12.0 - n3**3 / 30.0 - n3**4 / 60.0 - n3**5 / 105.0
    return jnp.where(small, series, exact)


def phi_rosenfeld(n):
    """Rosenfeld excess free-energy density [kT/nm^3] at one point, n = (n0..nV2)."""
    n0, n1, n2, n3, nV1, nV2 = n
    om = 1.0 - jnp.clip(n3, 0.0, N3_MAX)
    return (-n0 * jnp.log(om) + (n1 * n2 - nV1 * nV2) / om
            + (n2**3 - 3.0 * n2 * nV2**2) / (24.0 * jnp.pi * om**2))


def phi_whitebear(n):
    """White Bear (Roth et al. 2002) density; reduces to BMCSL in the bulk."""
    n0, n1, n2, n3, nV1, nV2 = n
    n3c = jnp.clip(n3, 0.0, N3_MAX)
    om = 1.0 - n3c
    return (-n0 * jnp.log(om) + (n1 * n2 - nV1 * nV2) / om
            + (n2**3 - 3.0 * n2 * nV2**2) * _wb_f3(n3c) / (36.0 * jnp.pi * om**2))


def derivs_from_phi(phi):
    """dPhi/dn_alpha by automatic differentiation; returns a function of n (6, ...)."""
    g = jax.grad(phi)

    def derivs(n):
        flat = n.reshape(6, -1)
        return jax.vmap(g, in_axes=1, out_axes=1)(flat).reshape(n.shape)
    return derivs


FMT_DERIVS = {"rosenfeld": rosenfeld_derivs, "whitebear": derivs_from_phi(phi_whitebear)}


def _conv(f, k, dz):
    return jnp.convolve(f, k, mode="same", precision=jax.lax.Precision.HIGHEST) * dz


# Sign of each back-convolution term: vector weights enter with a minus sign.
_BACK_SIGN = np.array([1.0, 1.0, 1.0, 1.0, -1.0, -1.0])


def fmt_mu_nonlocal(rho, kernels, dz, derivs=rosenfeld_derivs):
    """Nonlocal FMT mu_hs [kT] on a uniform grid (Rosenfeld unless ``derivs`` given).

    rho: (S, M) densities; kernels: (S, 6, K). Returns (S, M).
    """
    conv_sk = jax.vmap(jax.vmap(_conv, in_axes=(None, 0, None)), in_axes=(0, 0, None))
    n = jnp.sum(conv_sk(rho, kernels, dz), axis=0)            # (6, M)
    d = derivs(n)                                             # (6, M)
    back = jax.vmap(jax.vmap(_conv, in_axes=(0, 0, None)), in_axes=(None, 0, None))
    terms = back(d, kernels, dz)                              # (S, 6, M)
    return jnp.einsum("a,sam->sm", jnp.asarray(_BACK_SIGN), terms)


def fmt_mu_local(rho, R, derivs=rosenfeld_derivs):
    """Uniform-limit (scaled-particle) FMT mu_hs [kT].

    rho: (S, ...) densities; R: (S,) radii. Returns (S, ...).
    """
    Rb = R.reshape((-1,) + (1,) * (rho.ndim - 1))
    n0 = jnp.sum(rho, axis=0)
    n1 = jnp.sum(rho * Rb, axis=0)
    n2 = 4.0 * jnp.pi * jnp.sum(rho * Rb**2, axis=0)
    n3 = (4.0 * jnp.pi / 3.0) * jnp.sum(rho * Rb**3, axis=0)
    z = jnp.zeros_like(n0)
    d0, d1, d2, d3, _, _ = derivs(jnp.stack([n0, n1, n2, n3, z, z]))
    return d0 + d1 * Rb + d2 * 4.0 * jnp.pi * Rb**2 + d3 * (4.0 * jnp.pi / 3.0) * Rb**3


def _sqrt0(x):
    """sqrt(max(x, 0)) with a zero (not NaN) derivative where x <= 0 (empty regions)."""
    pos = x > 0.0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, x, 1.0)), 0.0)


def msa_gamma(rho, Z, sigma, lB):
    """MSA screening parameter Gamma(z) [nm^-1]; rho (S, ...)."""
    shape = (-1,) + (1,) * (rho.ndim - 1)
    Zb, sb = Z.reshape(shape), sigma.reshape(shape)

    def rhs(G):
        return _sqrt0(jnp.pi * lB * jnp.sum(rho * Zb**2 / (1.0 + G * sb)**2, axis=0))

    G0 = _sqrt0(jnp.pi * lB * jnp.sum(rho * Zb**2, axis=0))

    # Damped fixed point with the tutorial's global stopping rule.
    def cond(c):
        it, _, done = c
        return (it < MSA_MAXIT) & (~done)

    def body(c):
        it, G, _ = c
        Gn = rhs(G)
        done = jnp.max(jnp.abs(Gn - G)) < MSA_TOL
        return it + 1, jnp.where(done, Gn, 0.5 * (G + Gn)), done

    _, G, _ = jax.lax.while_loop(cond, body, (0, G0, False))
    return G


def msa_mu(rho, Z, sigma, lB):
    G = msa_gamma(rho, Z, sigma, lB)
    shape = (-1,) + (1,) * (rho.ndim - 1)
    Zb, sb = Z.reshape(shape), sigma.reshape(shape)
    return -Zb**2 * lB * G / (1.0 + G * sb)


class ExcessFunctional(eqx.Module):
    """Bulk-subtracted beta mu_ex(z) for an Electrolyte on a Grid1D."""

    kernels: jnp.ndarray       # (S, 6, K)
    mu_hs_bulk_nl: jnp.ndarray  # (S,)
    mu_hs_bulk_loc: jnp.ndarray  # (S,)
    mu_msa_bulk: jnp.ndarray   # (S,)
    ec_kernels: jnp.ndarray    # (S, S, K_ec) nonlocal-MSA kernels (x dz), or empty
    use_msa: bool = eqx.field(static=True)
    msa: str = eqx.field(static=True)
    ec_half: int = eqx.field(static=True)
    fmt: str = eqx.field(static=True)
    dmu_clip: tuple = eqx.field(static=True)
    rho_cap: float = eqx.field(static=True)

    def __init__(self, el: Electrolyte, grid: Grid1D, use_msa=True, msa="local",
                 fmt="rosenfeld", dmu_clip=(DMU_LO, DMU_HI), rho_cap=RHO_CAP):
        """dmu_clip: guard on the returned excess mu [kT]. The default [-30, 60]
        comes from the dilute Liu (2020) tutorial; at molten-salt coupling the
        contact correlation potential legitimately exceeds 30 kT, and that clip
        then creates a spurious capacitance transition (plan P2.3), so use a
        wide range there, e.g. (-500, 500)."""
        self.dmu_clip = (float(dmu_clip[0]), float(dmu_clip[1]))
        self.rho_cap = float(rho_cap)
        if msa not in ("local", "nonlocal"):
            raise ValueError(f"msa must be 'local' or 'nonlocal', got {msa!r}")
        if fmt not in FMT_DERIVS and fmt != "none":
            raise ValueError(f"fmt must be one of {sorted(FMT_DERIVS) + ['none']}, got {fmt!r}")
        self.msa, self.fmt = msa, fmt
        dfn = FMT_DERIVS.get(fmt, rosenfeld_derivs)   # bulk refs unused when fmt == "none"
        if use_msa and msa == "nonlocal":
            k, half = build_planar_kernels_np(
                list(np.asarray(el.Z)), list(np.asarray(el.sigma)),
                list(np.asarray(el.rho_b)), float(el.lB), grid.dz_fine)
            self.ec_kernels, self.ec_half = jnp.asarray(k), int(half)
        else:
            self.ec_kernels, self.ec_half = jnp.zeros((0, 0, 1)), 0
        dz = grid.dz_fine
        R = 0.5 * np.asarray(el.sigma)
        nh = max(int(np.ceil(r / dz)) + 1 for r in R)
        self.kernels = jnp.asarray(np.stack([planar_kernels(r, dz, nh) for r in R]))
        self.use_msa = bool(use_msa)

        n_aux = grid.z_aux.shape[0]
        rho_b = el.rho_b[:, None] * jnp.ones((1, n_aux))
        self.mu_hs_bulk_nl = fmt_mu_nonlocal(rho_b, self.kernels, dz, dfn)[:, n_aux // 2]
        self.mu_hs_bulk_loc = fmt_mu_local(el.rho_b, jnp.asarray(R), dfn)
        self.mu_msa_bulk = msa_mu(el.rho_b[:, None], el.Z, el.sigma, el.lB)[:, 0]

    def __call__(self, rho, el: Electrolyte, grid: Grid1D):
        """rho: (S, N) on grid.z. Returns clipped beta*(mu_ex - mu_ex_bulk), (S, N)."""
        nf = grid.nf
        rc = jnp.minimum(rho, self.rho_cap)
        if self.fmt == "none":
            # point ions (Poisson-Boltzmann / PNP limit): only the hard-wall exclusion remains
            dmu = jnp.zeros_like(rc)
            if self.use_msa and self.msa == "local":
                dmu = dmu + msa_mu(rc, el.Z, el.sigma, el.lB) - self.mu_msa_bulk[:, None]
            elif self.use_msa:
                tail = jax.vmap(lambda r: jnp.interp(grid.z_aux[nf:], grid.z, r))(rc)
                r_aux = jnp.concatenate([rc[:, :nf], tail], axis=1)
                dmu = dmu.at[:, :nf].add((1.0 - grid.blend[None, :]) * self._mu_ec_nonlocal(r_aux, el)[:, :nf])
            return jnp.clip(dmu, *self.dmu_clip)

        # nonlocal FMT on the uniform auxiliary grid (fine nodes coincide with it)
        tail = jax.vmap(lambda r: jnp.interp(grid.z_aux[nf:], grid.z, r))(rc)
        r_aux = jnp.concatenate([rc[:, :nf], tail], axis=1)
        dfn = FMT_DERIVS[self.fmt]
        mu_nl = fmt_mu_nonlocal(r_aux, self.kernels, grid.dz_fine, dfn)
        dnl = mu_nl[:, :nf] - self.mu_hs_bulk_nl[:, None]

        dl = fmt_mu_local(rc, 0.5 * el.sigma, dfn) - self.mu_hs_bulk_loc[:, None]
        b = grid.blend[None, :]
        dmu = dl.at[:, :nf].set((1.0 - b) * dnl + b * dl[:, :nf])

        if self.use_msa and self.msa == "local":
            dmu = dmu + msa_mu(rc, el.Z, el.sigma, el.lB) - self.mu_msa_bulk[:, None]
        elif self.use_msa:
            dmu = dmu.at[:, :nf].add((1.0 - b) * self._mu_ec_nonlocal(r_aux, el)[:, :nf])
        return jnp.clip(dmu, *self.dmu_clip)

    def _mu_ec_nonlocal(self, r_aux, el):
        """-sum_b cbar_ab * drho_b on the aux grid; drho = -rho_b behind the wall."""
        h = self.ec_half
        drho = r_aux - el.rho_b[:, None]
        drho = jnp.concatenate([jnp.broadcast_to(-el.rho_b[:, None], (drho.shape[0], h)), drho], axis=1)
        conv = jax.vmap(jax.vmap(lambda f, k: jnp.convolve(
            f, k, mode="same", precision=jax.lax.Precision.HIGHEST), in_axes=(0, 0)),
            in_axes=(None, 0))(drho, self.ec_kernels)          # (S_a, S_b, M + h)
        return -jnp.sum(conv, axis=1)[:, h:]
