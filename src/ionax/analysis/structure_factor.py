"""Structure factor S(k) from excess free energy functionals.

S(k) = 1 / (1 − ρ · ĉ₂(k))

where ĉ₂(k) is the Fourier-space pair direct correlation function obtained
via automatic differentiation of the excess free energy (O(N) cost).

Usage
-----
    result = compute_structure_factor(functional, state, "Na+")
    k_peak, S_peak = result.first_peak()    # first diffraction peak
    chi_T = result.chi_T()                  # isothermal compressibility

References
----------
Hansen & McDonald, "Theory of Simple Liquids", Ch. 3 (OZ relation).
"""

from __future__ import annotations

import dataclasses

import jax.numpy as jnp
from jaxtyping import Array

from ionax.core.state import SystemState
from ionax.cdft.functional import ExcessFreeEnergy
from ionax.analysis.dcf import compute_c2_fourier, _k_abs


@dataclasses.dataclass
class StructureFactorResult:
    """Radially-binned S(k) and derived thermodynamic quantities."""

    k: Array       # wavenumber bin centres (nm⁻¹)
    Sk: Array      # S(k) radially averaged
    rho_bulk: float

    def chi_T(self) -> float:
        """Isothermal compressibility χ_T = S(k→0) / ρ."""
        return float(self.Sk[0]) / self.rho_bulk

    def first_peak(self) -> tuple[float, float]:
        """Position and height of the first peak in S(k)."""
        idx = int(jnp.nanargmax(self.Sk))
        return float(self.k[idx]), float(self.Sk[idx])


def compute_structure_factor(
    functional: ExcessFreeEnergy,
    state: SystemState,
    species_name: str,
    n_bins: int = 100,
) -> StructureFactorResult:
    """Compute S(k) via autodiff pair DCF.

    S(k) = 1 / (1 − ρ · ĉ₂(k))

    Parameters
    ----------
    functional : ExcessFreeEnergy
    state : SystemState
        Uniform bulk state (SystemState.initialize gives this).
    species_name : str
    n_bins : int
        Number of radial k-bins.

    Returns
    -------
    StructureFactorResult
    """
    sp = state.get_species(species_name)
    rho_bulk = float(sp.bulk_density)
    grid = state.grid

    c2_hat_3d = compute_c2_fourier(functional, state, species_name)
    S_3d = 1.0 / (1.0 - rho_bulk * c2_hat_3d.real)

    # Radial average over |k| bins
    k_abs = _k_abs(grid)
    k_max = float(jnp.max(k_abs))
    dk = k_max / n_bins
    k_centers = (jnp.arange(n_bins) + 0.5) * dk

    bins_k = jnp.clip(jnp.floor(k_abs / dk).astype(jnp.int32), 0, n_bins - 1)
    S_sum = jnp.zeros(n_bins).at[bins_k.ravel()].add(S_3d.ravel())
    counts = jnp.zeros(n_bins).at[bins_k.ravel()].add(1.0)
    # Bins with no k-grid points → NaN (avoids spurious spikes)
    Sk = jnp.where(counts > 0, S_sum / counts, jnp.nan)

    return StructureFactorResult(k=k_centers, Sk=Sk, rho_bulk=rho_bulk)


def compressibility_route(
    functional: ExcessFreeEnergy,
    state: SystemState,
    species_name: str,
) -> float:
    """Isothermal compressibility χ_T from S(k→0) without full radial binning.

    χ_T = S(0) / ρ = 1 / [ρ(1 − ρ·ĉ₂(0))]

    This is a fast scalar check (no binning overhead).
    """
    sp = state.get_species(species_name)
    rho_bulk = float(sp.bulk_density)
    c2_hat_3d = compute_c2_fourier(functional, state, species_name)
    S0 = 1.0 / (1.0 - rho_bulk * float(c2_hat_3d[0, 0, 0].real))
    return S0 / rho_bulk
