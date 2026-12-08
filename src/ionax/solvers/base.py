"""
Abstract base class for all equilibrium PNP-cDFT solvers.

Every solver (Gummel, Newton-Krylov, variational) implements this contract,
so callers can swap algorithms without changing any downstream code.
"""

from abc import ABC, abstractmethod
from typing import Dict, Optional, Tuple

import equinox as eqx

from ionax.core.state import SystemState, SimulationResult


class SolverConfig(eqx.Module):
    """Shared configuration for all equilibrium solvers."""
    max_iterations: int = 1000
    tolerance_potential: float = 1e-6
    tolerance_density: float = 1e-5
    tolerance_residual: float = 0.0  # |F|_2 threshold; 0.0 disables (backward-compat)
    verbose: bool = True
    save_history: bool = False
    history_interval: int = 10
    anderson_depth: int = 0      # 0 = disabled; >= 2 uses Anderson mixing
    anderson_damping: float = 1.0  # β ∈ (0,1]: 1=no damping, <1 breaks 2-cycles


class AbstractEquilibriumSolver(ABC):
    """
    Interface for equilibrium PNP-cDFT solvers.

    The two required methods are solve_step() and solve().
    compute_flux() and compute_conductivity() are derived from solve_step,
    but solvers may override them for efficiency.
    """

    # ── Required ─────────────────────────────────────────────────────────────

    @abstractmethod
    def solve_step(
        self,
        state: SystemState,
    ) -> Tuple[SystemState, float, float]:
        """
        One solver iteration.

        Returns:
            (new_state, error_potential, error_density)
        """

    @abstractmethod
    def solve(
        self,
        initial_state: Optional[SystemState] = None,
    ) -> SimulationResult:
        """
        Run to convergence.

        Returns:
            SimulationResult with the converged state and optional history.
        """

    @abstractmethod
    def compute_flux(
        self,
        state: SystemState,
    ) -> Dict[str, Tuple]:
        """
        Compute ion flux vectors (Jx, Jy, Jz) for each species.

        Returns:
            Dict mapping species name → (Jx, Jy, Jz) arrays.
        """

    # ── Derived ──────────────────────────────────────────────────────────────

    def compute_conductivity(
        self,
        state: SystemState,
        applied_voltage: float,
        direction: int = 1,
    ) -> Dict[str, float]:
        """
        Ionic conductivity from the flux integral (Meng et al. Eq. 6):

            σ_c = J̄_direction / E_direction

        where J̄ is the mean flux in the transport direction and E = V/L.
        Converts to S/cm.

        This is more accurate than the Nernst-Einstein approximation because
        it captures the non-uniform density profile (space-charge layers).
        """
        import jax.numpy as jnp
        from ionax.core.constants import ELEMENTARY_CHARGE

        grid = state.grid
        L = (grid.lx, grid.ly, grid.lz)[direction]

        if abs(applied_voltage) < 1e-30:
            return {sp.name: 0.0 for sp in state.species}

        E_nm = applied_voltage / L              # V / nm
        E_m  = E_nm * 1e9                       # V / m

        fluxes = self.compute_flux(state)
        conductivities = {}

        for sp in state.species:
            J_dir = fluxes[sp.name][direction]
            J_avg_nm = float(jnp.mean(J_dir))

            # Unit path (D in cm²/s, ρ in nm⁻³, ∇μ in nm⁻¹):
            #   J_code  [cm²/s × nm⁻⁴]
            #         = J_code × 1e14  [nm⁻²/s]   (1 cm² = 1e14 nm²)
            #         × 1e18           [m⁻²/s]    (1/nm² = 1e18/m²)
            #         = J_code × 1e32  [m⁻²/s]
            #
            # σ [S/m]  = −z · e · J_code × 1e32 / E_m
            #   (minus because E_m = +dφ/dy > 0, E_field = −dφ/dy < 0,
            #    and for Li⁺ the particle flux J_y < 0; product gives σ > 0)
            # σ [S/cm] = σ [S/m] × 0.01
            sigma_cm = (
                -sp.valence * ELEMENTARY_CHARGE
                * J_avg_nm * 1e32
                / E_m
                * 0.01
            )
            conductivities[sp.name] = sigma_cm

        return conductivities
