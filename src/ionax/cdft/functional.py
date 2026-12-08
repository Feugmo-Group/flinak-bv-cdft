"""
Unified excess free energy interface for PNP-cDFT.

ExcessFreeEnergy is the single contract that both the equilibrium solvers
(Gummel, Newton-Krylov, variational) and the transient solver consume.
Adding a new functional (e.g. a learned correction) requires only implementing
this ABC — no changes to any solver.
"""

from abc import abstractmethod
from typing import Dict, Optional, Tuple

import jax.numpy as jnp
import equinox as eqx
from jaxtyping import Array, Float

from ionax.core.state import Grid, Species, SystemState
from ionax.core.constants import bjerrum_length
from ionax.cdft.fmt import FundamentalMeasureTheory, FMTVariant
from ionax.cdft.electrostatics import (
    MeanSphericalApproximation,
    ShortRangeInteractions,
)


class ExcessFreeEnergy(eqx.Module):
    """
    Abstract interface for excess free energy functionals.

    Both chemical_potential() (functional derivative) and free_energy() (scalar
    integral) must be implemented so that solvers can use either the
    Gummel/Newton-Krylov path (needs μ_ex) or the variational path (needs F_ex).
    """

    @abstractmethod
    def chemical_potential(
        self,
        state: SystemState,
        species_name: str,
    ) -> Float[Array, "nx ny nz"]:
        """
        Return μ_i^ex(r) = δF^ex / δρ_i(r)  [in kT units].
        """

    @abstractmethod
    def free_energy(
        self,
        state: SystemState,
    ) -> float:
        """
        Return the total excess free energy F^ex  [in kT units].
        Required for the variational (L-BFGS) solver and energy diagnostics.
        """

    def all_chemical_potentials(
        self,
        state: SystemState,
    ) -> Dict[str, Float[Array, "nx ny nz"]]:
        """Compute μ_i^ex for every species in state."""
        return {
            sp.name: self.chemical_potential(state, sp.name)
            for sp in state.species
        }


class TotalExcessFreeEnergy(ExcessFreeEnergy):
    """
    Full PNP-cDFT excess free energy:
        F^ex = F^ex_hs  (FMT hard-sphere)
             + F^ex_el  (MSA electrostatic correlations)
             + F^ex_C   (Coulomb mean-field, encoded via Poisson)
             + F^ex_sh  (square-well short-range, optional)

    This is the functional described in Meng et al. (2014) Eq. (2.12).
    """

    fmt: FundamentalMeasureTheory
    msa: MeanSphericalApproximation
    short_range: Optional[ShortRangeInteractions]
    include_msa: bool = eqx.field(static=True, default=True)

    def __init__(
        self,
        species: Tuple[Species, ...],
        grid: Grid,
        fmt_variant: FMTVariant = FMTVariant.WHITE_BEAR,
        well_depths: Optional[Dict[Tuple[str, str], float]] = None,
        gamma: float = 1.2,
        lattice_densities: Optional[Dict] = None,
        use_warp: bool = False,
        include_msa: bool = True,
    ):
        # include_msa=False drops the MSA electrostatic-correlation term.  Use
        # this when V_ext is derived from an atomistic trajectory (e.g. Boltzmann
        # inversion of MD): such a potential ALREADY contains ion-ion
        # correlations, so an added MSA term double-counts them.  It also removes
        # the indefinite low-k Hessian that the (grid-singular) MSA kernel
        # introduces, restoring a positive-definite Newton Jacobian.
        self.include_msa = include_msa
        lattice_sigma = None
        lattice_density_arrays = None
        if lattice_densities is not None:
            lattice_sigma = {k: v["sigma"] for k, v in lattice_densities.items()}
            lattice_density_arrays = {k: v["density"] for k, v in lattice_densities.items()}
        self.fmt = FundamentalMeasureTheory(
            species, grid, variant=fmt_variant,
            lattice_sigma=lattice_sigma,
            lattice_densities=lattice_density_arrays,
            use_warp=use_warp,
        )
        self.msa = MeanSphericalApproximation(grid)
        # Note: mean-field Coulomb (CoulombInteractions) is intentionally omitted.
        # It is handled explicitly by the Gummel Poisson step; including it here
        # would double-count the electrostatic free energy.
        self.short_range = (
            ShortRangeInteractions(grid, well_depths, gamma, lattice_densities)
            if well_depths is not None
            else None
        )

    # ── chemical potential ──────────────────────────────────────────────────

    def chemical_potential(
        self,
        state: SystemState,
        species_name: str,
    ) -> Float[Array, "nx ny nz"]:
        """
        μ_i^ex = μ_i^hs + μ_i^el + μ_i^C + μ_i^sh  [kT units].
        """
        mu = self.fmt.chemical_potential(state, species_name)
        if self.include_msa:
            mu = mu + self.msa.chemical_potential(state, species_name)
        if self.short_range is not None:
            mu = mu + self.short_range.chemical_potential(state, species_name)
        return mu

    def chemical_potential_components(
        self,
        state: SystemState,
        species_name: str,
    ) -> Dict[str, Float[Array, "nx ny nz"]]:
        """Return each component separately (useful for diagnostics)."""
        comps = {
            "hard_sphere": self.fmt.chemical_potential(state, species_name),
            "electrostatic_corr": (
                self.msa.chemical_potential(state, species_name)
                if self.include_msa else jnp.zeros(state.grid.shape)
            ),
            "coulomb": jnp.zeros(state.grid.shape),  # handled by Poisson; not in mu_ex
            "short_range": (
                self.short_range.chemical_potential(state, species_name)
                if self.short_range is not None
                else jnp.zeros(state.grid.shape)
            ),
        }
        return comps

    # ── free energy scalar ──────────────────────────────────────────────────

    def free_energy_components(self, state: SystemState) -> Dict[str, Array]:
        """
        Return each free energy component as a dict [kT units].

        Values are JAX scalar arrays (not Python floats) for JIT compatibility.
        Use float() on the returned values outside of JIT if needed.
        """
        dV = state.grid.volume_element

        weighted = self.fmt.compute_weighted_densities(state.densities, state.species)
        F_hs = jnp.sum(self.fmt.free_energy_density(weighted)) * dV

        F_sh = jnp.zeros(())
        if self.short_range is not None:
            for sp in state.species:
                # Meng 2014 Eq. (2.23): F_sh carries 1/2 for mobile-mobile
                # pairs (built into mu_mm) and factor 1 for the mobile-lattice
                # cross term — regardless of the lattice_mu_factor convention
                # used in the Euler-Lagrange μ_sh (Eq. 2.24).
                mu_mm, mu_lat = self.short_range.chemical_potential_parts(
                    state, sp.name
                )
                rho = state.densities[sp.name]
                F_sh = F_sh + jnp.sum(rho * (mu_mm + mu_lat)) * dV

        F_el = jnp.zeros(())
        if self.include_msa:
            for sp in state.species:
                mu_el = self.msa.chemical_potential(state, sp.name)
                delta_rho = state.densities[sp.name] - sp.bulk_density
                F_el = F_el + jnp.sum(delta_rho * mu_el) * dV * 0.5

        return {"F_hs": F_hs, "F_sh": F_sh, "F_el": F_el, "F_C": jnp.zeros(()),
                "F_total": F_hs + F_sh + F_el}

    def free_energy(self, state: SystemState) -> Array:
        """
        F^ex = ∫ Φ_hs dr  +  F^el_MSA  +  F^C  +  F^sh  [kT units].

        The hard-sphere term integrates the FMT free energy density.
        The other terms are computed from their mean-field / second-order forms.
        This scalar is needed by the variational (L-BFGS) solver.

        Returns a JAX scalar array for JIT compatibility.
        """
        dV = state.grid.volume_element

        # Hard-sphere: F^hs = ∫ Φ_hs(r) dr
        weighted = self.fmt.compute_weighted_densities(
            state.densities, state.species
        )
        phi_hs = self.fmt.free_energy_density(weighted)
        F_hs = jnp.sum(phi_hs) * dV

        # Short-range: F^sh per Meng 2014 Eq. (2.23) — 1/2 for mobile-mobile
        # (built into mu_mm), factor 1 for mobile-lattice, independent of the
        # lattice_mu_factor convention applied in the Euler-Lagrange μ_sh.
        F_sh = jnp.zeros(())
        if self.short_range is not None:
            for sp in state.species:
                mu_mm, mu_lat = self.short_range.chemical_potential_parts(
                    state, sp.name
                )
                rho = state.densities[sp.name]
                F_sh = F_sh + jnp.sum(rho * (mu_mm + mu_lat)) * dV

        # MSA electrostatic correlation: F^el = -(1/2) Σ_{ij} ∫∫ C²_ij Δρ_i Δρ_j
        # = (1/2) Σ_i ∫ Δρ_i μ^el_i dr  (from second-order expansion)
        F_el = jnp.zeros(())
        if self.include_msa:
            for sp in state.species:
                mu_el = self.msa.chemical_potential(state, sp.name)
                delta_rho = state.densities[sp.name] - sp.bulk_density
                F_el = F_el + jnp.sum(delta_rho * mu_el) * dV * 0.5

        return F_hs + F_sh + F_el
