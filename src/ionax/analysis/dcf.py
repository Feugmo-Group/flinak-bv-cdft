"""Direct correlation functions via automatic differentiation.

c₁(r) = −μ^ex_i(r)                          (one-body DCF)
c₂(r,r') = −δμ^ex_i(r)/δρ_i(r')            (two-body pair DCF)

For a uniform bulk fluid translational invariance gives c₂(r,r') = c₂(|r−r'|),
so a single Hessian-vector product (forward-over-reverse AD) suffices — O(N) cost.

Usage
-----
    state = SystemState.initialize(grid, species, T, eps_r)   # uniform bulk
    result = analyse_dcf(functional, state, "Li+")
    print(result.chi_T())          # isothermal compressibility
    print(result.structure_factor_radial())   # S(k) bins
"""

from __future__ import annotations

import dataclasses
from typing import Optional

import jax
import jax.numpy as jnp
import equinox as eqx
from jaxtyping import Array

from ionax.core.state import Grid, SystemState
from ionax.cdft.functional import ExcessFreeEnergy


def _k_abs(grid: Grid) -> Array:
    """Magnitude of wavevectors |k|, shape (nx, ny, nz)."""
    kx, ky, kz = grid.k_vectors
    KX, KY, KZ = jnp.meshgrid(kx, ky, kz, indexing="ij")
    return jnp.sqrt(KX**2 + KY**2 + KZ**2)


def compute_c1(
    functional: ExcessFreeEnergy,
    state: SystemState,
    species_name: str,
) -> Array:
    """One-body DCF c₁(r) = −μ^ex_i(r).

    Returns
    -------
    c1 : Array, shape (nx, ny, nz)
    """
    return -functional.chemical_potential(state, species_name)


def compute_c2_bulk(
    functional: ExcessFreeEnergy,
    state: SystemState,
    species_name: str,
) -> Array:
    """Pair DCF c₂(r) at uniform bulk density via forward-over-reverse AD.

    Uses a Hessian-vector product (O(N)) — avoids the full O(N²) Hessian.

    The formula follows from:
        c₂(r) = −δμ^ex(r)/δρ(r')    evaluated at bulk (uniform) ρ

    Implementation
    --------------
    Define μ_ex(ρ)[r] as a function of the density field.  We apply jax.jvp
    with a discrete delta at the origin (mass 1) to get one column of
    the Jacobian −dμ_ex/dρ, which equals c₂(r − 0) = c₂(r).

    Parameters
    ----------
    functional : ExcessFreeEnergy
    state : SystemState
        Should be at uniform bulk density (SystemState.initialize gives this).
    species_name : str

    Returns
    -------
    c2 : Array, shape (nx, ny, nz)
        Real-space pair DCF; origin at grid index [0, 0, 0].
    """
    names = tuple(sp.name for sp in state.species)
    i = names.index(species_name)
    dV = float(state.grid.volume_element)
    rho_i = state.densities[species_name]

    def mu_ex_of_rho_i(rho: Array) -> Array:
        new_state = eqx.tree_at(
            lambda s: s.densities[species_name], state, rho
        )
        return functional.chemical_potential(new_state, species_name)

    # Discrete delta at origin: ∫ v dr = dV * (1/dV) = 1 → mass 1
    v = jnp.zeros_like(rho_i).at[0, 0, 0].set(1.0 / dV)

    # jvp: Hv[r] = Σ_{r'} (∂μ_ex[r]/∂ρ[r']) v[r'] = (1/dV) ∂μ_ex[r]/∂ρ[0]
    # c₂(r) = −∂μ_ex[r]/∂ρ[0] / dV² … but μ_ex already absorbed one 1/dV,
    # so c₂(r) = −Hv[r] (no extra division needed; derivation in docstring).
    _, Hv = jax.jvp(mu_ex_of_rho_i, (rho_i,), (v,))
    return -Hv


def compute_c2_fourier(
    functional: ExcessFreeEnergy,
    state: SystemState,
    species_name: str,
) -> Array:
    """Fourier-space pair DCF ĉ₂(k) at bulk density.

    ĉ₂(k) = FFT(c₂(r)) · dV

    Returns
    -------
    c2_hat : Array, shape (nx, ny, nz), complex
    """
    c2 = compute_c2_bulk(functional, state, species_name)
    return jnp.fft.fftn(c2) * state.grid.volume_element


@dataclasses.dataclass
class DCFResult:
    """Container for direct correlation function analysis results."""

    r: Array           # radial distance bin centres (nm)
    c2_radial: Array   # c₂(r) radially averaged
    k: Array           # wavenumber bin centres (nm⁻¹)
    c2_hat_radial: Array  # Re[ĉ₂(k)] radially averaged
    rho_bulk: float    # bulk density (nm⁻³)

    def structure_factor_radial(self) -> Array:
        """S(k) = 1 / (1 − ρ · ĉ₂(k)) along radial k bins."""
        return 1.0 / (1.0 - self.rho_bulk * self.c2_hat_radial)

    def chi_T(self) -> float:
        """Isothermal compressibility χ_T = S(k→0) / ρ."""
        return float(self.structure_factor_radial()[0]) / self.rho_bulk


def analyse_dcf(
    functional: ExcessFreeEnergy,
    state: SystemState,
    species_name: str,
    n_bins: int = 80,
) -> DCFResult:
    """Compute c₂(r) and ĉ₂(k) with radial binning.

    Parameters
    ----------
    functional : ExcessFreeEnergy
    state : SystemState
        Uniform bulk state (SystemState.initialize).
    species_name : str
    n_bins : int
        Number of radial bins for both r and k averages.

    Returns
    -------
    DCFResult
    """
    grid = state.grid
    sp = state.get_species(species_name)

    c2_3d = compute_c2_bulk(functional, state, species_name)
    c2_hat_3d = jnp.fft.fftn(c2_3d) * grid.volume_element

    # ── real-space radial binning (minimum-image) ──────────────────────────
    nx, ny, nz = grid.nx, grid.ny, grid.nz
    # Use the smallest box dimension for r_max
    r_max = min(grid.lx, grid.ly, grid.lz) / 2.0
    dr = r_max / n_bins
    r_centers = (jnp.arange(n_bins) + 0.5) * dr

    ix = jnp.arange(nx)
    iy = jnp.arange(ny)
    iz = jnp.arange(nz)
    x = jnp.where(ix > nx // 2, ix - nx, ix).astype(float) * grid.dx
    y = jnp.where(iy > ny // 2, iy - ny, iy).astype(float) * grid.dy
    z = jnp.where(iz > nz // 2, iz - nz, iz).astype(float) * grid.dz
    X, Y, Z = jnp.meshgrid(x, y, z, indexing="ij")
    r_dist = jnp.sqrt(X**2 + Y**2 + Z**2)

    bins_r = jnp.clip(jnp.floor(r_dist / dr).astype(jnp.int32), 0, n_bins - 1)
    c2_sum = jnp.zeros(n_bins).at[bins_r.ravel()].add(c2_3d.ravel())
    counts_r = jnp.zeros(n_bins).at[bins_r.ravel()].add(1.0)
    c2_r = jnp.where(counts_r > 0, c2_sum / counts_r, jnp.nan)

    # ── k-space radial binning ─────────────────────────────────────────────
    k_abs = _k_abs(grid)
    k_max = float(jnp.max(k_abs))
    dk = k_max / n_bins
    k_centers = (jnp.arange(n_bins) + 0.5) * dk

    bins_k = jnp.clip(jnp.floor(k_abs / dk).astype(jnp.int32), 0, n_bins - 1)
    c2k_sum = jnp.zeros(n_bins).at[bins_k.ravel()].add(c2_hat_3d.real.ravel())
    counts_k = jnp.zeros(n_bins).at[bins_k.ravel()].add(1.0)
    c2k_r = jnp.where(counts_k > 0, c2k_sum / counts_k, jnp.nan)

    return DCFResult(
        r=r_centers,
        c2_radial=c2_r,
        k=k_centers,
        c2_hat_radial=c2k_r,
        rho_bulk=float(sp.bulk_density),
    )
