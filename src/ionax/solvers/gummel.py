"""
Gummel iteration solver for the equilibrium PNP-cDFT system.

Key improvements over the original core/solver.py:
  1. The Nernst-Planck step solves the full elliptic problem -∇·(D̄∇ρ̄)=0
     via conjugate gradient instead of the broken explicit-Euler step.
  2. Slotboom boundary conditions are applied correctly on ρ̄, not ρ.
  3. The conductivity uses the flux integral (Meng et al. Eq. 6) instead
     of the bulk Nernst-Einstein approximation.
  4. All cDFT is delegated to TotalExcessFreeEnergy (clean separation).

Reference: Meng, Zheng, Lin, Sushko (2014) arXiv:1407.0674v1.
"""

import time
from typing import Dict, Optional, Tuple

import jax.numpy as jnp
import equinox as eqx
import numpy as np
from jaxtyping import Array, Float

from ionax.core.state import Grid, Species, SystemState, SimulationResult
from ionax.core.constants import (
    bjerrum_length,
    ELEMENTARY_CHARGE,
)
from ionax.cdft.fmt import FMTVariant
from ionax.cdft.functional import TotalExcessFreeEnergy
from ionax.numerics.convolution import (
    build_poisson_kernel,
    solve_poisson_fft,
    solve_poisson_dirichlet_y,
    slotboom_transform,
    slotboom_diffusion_coeff,
    inverse_slotboom,
    relaxation_update,
    gradient_central,
    diffusion_operator,
)
from ionax.numerics.linear_solvers import (
    solve_slotboom_cg,
    solve_np_scharfetter_gummel,
)
from ionax.solvers.base import AbstractEquilibriumSolver, SolverConfig


class GummelSolver(AbstractEquilibriumSolver):
    """
    Gummel iteration for the steady-state PNP-cDFT system.

    Algorithm per iteration (Meng et al. Figure 2):
      1. Solve Poisson for φ (FFT).
      2. Apply potential relaxation φ ← λ₁φ_new + (1-λ₁)φ_old.
      3. Compute μ_ex via cDFT (FMT + MSA + Coulomb + short-range).
      4. Compute Slotboom variables ρ̄, D̄ for each species.
      5. Set Dirichlet BCs on ρ̄ at y boundaries from bulk density.
      6. Solve -∇·(D̄∇ρ̄) = 0 via CG → recover ρ.
      7. Apply density relaxation ρ ← λ₂ρ_new + (1-λ₂)ρ_old.
      8. Check convergence.
    """

    def __init__(
        self,
        grid: Grid,
        species: Tuple[Species, ...],
        config: Optional[SolverConfig] = None,
        fmt_variant: FMTVariant = FMTVariant.WHITE_BEAR,
        well_depths: Optional[Dict[Tuple[str, str], float]] = None,
        lattice_densities: Optional[Dict] = None,
        potential_bc: Optional[Dict[str, Float[Array, "..."]]] = None,
        density_bc: Optional[Dict[str, Dict[str, Float[Array, "..."]]]] = None,
        fixed_charge: Optional[Float[Array, "nx ny nz"]] = None,
        external_potentials: Optional[Dict[str, Float[Array, "nx ny nz"]]] = None,
        # Gummel-specific
        lambda_potential: float = 0.2,
        lambda_density: float = 1.0,
        use_slotboom: bool = True,
        use_preconditioner: bool = True,
        np_cg_maxiter: int = 400,
        np_cg_tol: float = 1e-8,
        max_potential: float = 40.0,
        max_density: Optional[float] = None,
        include_msa: bool = True,
        # Compute backend — pass ComputeConfig to enable GPU/Warp dispatch
        compute=None,
    ):
        self.grid = grid
        self.species = species
        self.config = config or SolverConfig()
        self.lambda_potential = lambda_potential
        self.lambda_density = lambda_density
        self.use_slotboom = use_slotboom
        self.use_preconditioner = use_preconditioner
        self.np_cg_maxiter = np_cg_maxiter
        self.np_cg_tol = np_cg_tol
        self.max_potential = max_potential
        self.max_density = max_density
        # use_warp: driven by ComputeConfig.use_warp from the config file
        self.use_warp = bool(getattr(compute, "use_warp", False))

        # cDFT functional — pass use_warp so esFMTFunctional dispatches to GPU kernel
        self.functional = TotalExcessFreeEnergy(
            species, grid, fmt_variant=fmt_variant, well_depths=well_depths,
            lattice_densities=lattice_densities, use_warp=self.use_warp,
            include_msa=include_msa,
        )

        # Pre-computed Poisson kernel
        self.poisson_kernel = build_poisson_kernel(
            grid.nx, grid.ny, grid.nz, grid.lx, grid.ly, grid.lz
        )

        # Boundary conditions
        self.potential_bc = potential_bc
        self.density_bc = density_bc
        self.fixed_charge = (
            fixed_charge if fixed_charge is not None else jnp.zeros(grid.shape)
        )

        # Optional per-species external potential V_ext(r) in kT units
        # (e.g. an MLIP-derived Boltzmann-inverted landscape from
        # ionax.landscape).  Added into μ_ex alongside the cDFT terms; when
        # None (default) behavior is unchanged.  See
        # ionax.landscape.adapter.to_external_potential for construction.
        self.external_potentials = external_potentials

    # ── External potential hook ───────────────────────────────────────────────

    def _add_external_potential(
        self, mu_ex_all: Dict[str, Array]
    ) -> Dict[str, Array]:
        """Add the per-species external potential V_ext (kT) into μ_ex."""
        if self.external_potentials is None:
            return mu_ex_all
        out = dict(mu_ex_all)
        for name, v_ext in self.external_potentials.items():
            if name in out:
                out[name] = out[name] + v_ext
        return out

    # ── Anderson acceleration helpers ─────────────────────────────────────────

    def _state_to_vec(self, state: SystemState) -> np.ndarray:
        """Flatten (potential, densities) to a 1D numpy array."""
        parts = [np.array(state.potential).ravel()]
        for sp in self.species:
            parts.append(np.array(state.densities[sp.name]).ravel())
        return np.concatenate(parts)

    def _vec_to_state(self, vec: np.ndarray, template: SystemState) -> SystemState:
        """Reconstruct state from flat vector; other fields copied from template."""
        n = self.grid.n_points
        phi = jnp.array(vec[:n].reshape(self.grid.shape))
        state = eqx.tree_at(lambda s: s.potential, template, phi)
        new_densities = {}
        offset = n
        for sp in self.species:
            new_densities[sp.name] = jnp.maximum(
                jnp.array(vec[offset:offset + n].reshape(self.grid.shape)), 1e-30
            )
            offset += n
        state = eqx.tree_at(lambda s: s.densities, state, new_densities)
        return state

    def _anderson_mix(
        self,
        g_hist: list,   # list of numpy vecs: g(x_{k-m}), ..., g(x_k)
        f_hist: list,   # list of numpy vecs: f_{k-m}, ..., f_k
    ) -> np.ndarray:
        """Anderson type-2 update: x_{k+1} = g(x_k) + dG @ γ* where γ* = lstsq(dF, -f_k)."""
        m = len(g_hist)
        if m < 2:
            return g_hist[-1]
        G = np.column_stack(g_hist)
        F = np.column_stack(f_hist)
        dG = np.diff(G, axis=1)   # (N, m-1)
        dF = np.diff(F, axis=1)   # (N, m-1)
        f_cur = f_hist[-1]
        gamma, _, _, _ = np.linalg.lstsq(dF, -f_cur, rcond=None)
        return g_hist[-1] + dG @ gamma

    # ── Internal helpers ─────────────────────────────────────────────────────

    def _apply_potential_bc(self, phi: Array) -> Array:
        if self.potential_bc is None:
            return phi
        if "y_low" in self.potential_bc:
            phi = phi.at[:, 0, :].set(self.potential_bc["y_low"])
        if "y_high" in self.potential_bc:
            phi = phi.at[:, -1, :].set(self.potential_bc["y_high"])
        return phi

    def _apply_density_bc(self, rho: Array, species_name: str) -> Array:
        if self.density_bc is None or species_name not in self.density_bc:
            return rho
        bc = self.density_bc[species_name]
        if "y_low" in bc:
            rho = rho.at[:, 0, :].set(bc["y_low"])
        if "y_high" in bc:
            rho = rho.at[:, -1, :].set(bc["y_high"])
        return rho

    def _rho_bar_bc(
        self,
        rho_bulk: float,
        phi: Array,
        mu_ex: Array,
        valence: int,
    ) -> Tuple[Array, Array]:
        """
        Compute Slotboom BCs at y=0 and y=ny-1.

        ρ̄_bc = ρ_bulk · exp(q·φ*_bc + μ_ex_bc/kT)

        phi and mu_ex are in reduced kT units.
        """
        rho_bulk_arr = jnp.ones_like(phi[:, 0, :]) * rho_bulk

        exponent_low = jnp.clip(
            valence * phi[:, 0, :] + mu_ex[:, 0, :], -50.0, 50.0
        )
        exponent_high = jnp.clip(
            valence * phi[:, -1, :] + mu_ex[:, -1, :], -50.0, 50.0
        )

        rho_bar_low  = rho_bulk_arr * jnp.exp(exponent_low)
        rho_bar_high = rho_bulk_arr * jnp.exp(exponent_high)

        return rho_bar_low, rho_bar_high

    # ── Poisson solve ────────────────────────────────────────────────────────

    def _solve_poisson(self, state: SystemState) -> Array:
        """
        Solve -∇²φ = 4π l_B ρ_charge.

        When Dirichlet BCs are set in y (applied voltage), uses the mixed-BC
        solver: 2D FFT in (x,z) + tridiagonal Thomas in y.

        When no Dirichlet BCs are set, uses the fully periodic FFT solver.
        """
        charge = self.fixed_charge
        for sp in self.species:
            charge = charge + sp.valence * state.densities[sp.name]

        l_B = bjerrum_length(state.temperature, state.dielectric)
        rhs = 4.0 * jnp.pi * l_B * charge

        if self.potential_bc is not None and "y_low" in self.potential_bc:
            # Dirichlet in y — use mixed-BC solver (correct)
            phi = solve_poisson_dirichlet_y(
                rhs,
                dx=self.grid.dx, dy=self.grid.dy, dz=self.grid.dz,
                phi_y_low=self.potential_bc["y_low"],
                phi_y_high=self.potential_bc.get(
                    "y_high", jnp.zeros_like(self.potential_bc["y_low"])
                ),
            )
        else:
            # Fully periodic — FFT is correct
            phi = solve_poisson_fft(rhs, self.poisson_kernel)
            phi = self._apply_potential_bc(phi)

        return phi

    # ── NP solve ──────────────────────────────────────────────────────────────

    def _solve_nernst_planck(
        self,
        state: SystemState,
        mu_ex_all: Dict[str, Array],
    ) -> Dict[str, Array]:
        """
        Solve NP equations for all species.

        Two modes controlled by ``self.use_slotboom``:
          - True  (default): Slotboom transform + CG.  Faster JIT, but
            condition number ~ exp(|V_max|); requires well-screened init.
          - False: Scharfetter-Gummel flux + BiCGSTAB.  Robust for large
            potentials but very slow to JIT-trace at large grid sizes.
        """
        new_densities = {}

        for sp in self.species:
            mu_ex = mu_ex_all[sp.name]
            rho   = state.densities[sp.name]
            phi   = state.potential

            # Electrochemical driving potential V = z·φ + μ_ex  (kT units)
            V = sp.valence * phi + mu_ex

            if self.use_slotboom:
                # ── Slotboom transform + CG ──────────────────────────────
                D_bar = slotboom_diffusion_coeff(
                    sp.diffusion_coeff, phi, mu_ex, sp.valence
                )
                rho_bar = slotboom_transform(rho, phi, mu_ex, sp.valence)

                # BCs in Slotboom variables
                rho_bar_low, rho_bar_high = self._rho_bar_bc(
                    sp.bulk_density, phi, mu_ex, sp.valence,
                )

                # Override with user-specified density BCs (transformed)
                if self.density_bc is not None and sp.name in self.density_bc:
                    bc = self.density_bc[sp.name]
                    if "y_low" in bc:
                        exp_low = jnp.clip(
                            sp.valence * phi[:, 0, :] + mu_ex[:, 0, :],
                            -50.0, 50.0,
                        )
                        rho_bar_low = bc["y_low"] * jnp.exp(exp_low)
                    if "y_high" in bc:
                        exp_high = jnp.clip(
                            sp.valence * phi[:, -1, :] + mu_ex[:, -1, :],
                            -50.0, 50.0,
                        )
                        rho_bar_high = bc["y_high"] * jnp.exp(exp_high)

                rho_bar_new = solve_slotboom_cg(
                    rho_bar_init=rho_bar,
                    D_bar=D_bar,
                    bc_y_low=rho_bar_low,
                    bc_y_high=rho_bar_high,
                    dx=self.grid.dx,
                    dy=self.grid.dy,
                    dz=self.grid.dz,
                    maxiter=self.np_cg_maxiter,
                    tol=self.np_cg_tol,
                    use_preconditioner=self.use_preconditioner,
                )

                rho_new = inverse_slotboom(rho_bar_new, phi, mu_ex, sp.valence)
                rho_new = jnp.maximum(rho_new, 1e-30)
                if self.max_density is not None:
                    rho_new = jnp.minimum(rho_new, self.max_density)
            else:
                # ── Scharfetter-Gummel + BiCGSTAB ────────────────────────
                rho_bc_low  = jnp.ones_like(phi[:, 0, :]) * sp.bulk_density
                rho_bc_high = jnp.ones_like(phi[:, 0, :]) * sp.bulk_density

                if self.density_bc is not None and sp.name in self.density_bc:
                    bc = self.density_bc[sp.name]
                    if "y_low" in bc:
                        rho_bc_low = bc["y_low"]
                    if "y_high" in bc:
                        rho_bc_high = bc["y_high"]

                rho_new = solve_np_scharfetter_gummel(
                    rho_init=rho,
                    V=V,
                    D=sp.diffusion_coeff,
                    bc_y_low=rho_bc_low,
                    bc_y_high=rho_bc_high,
                    dx=self.grid.dx,
                    dy=self.grid.dy,
                    dz=self.grid.dz,
                    maxiter=self.np_cg_maxiter,
                    tol=self.np_cg_tol,
                    use_warp=self.use_warp,
                )

            rho_new = self._apply_density_bc(rho_new, sp.name)
            new_densities[sp.name] = rho_new

        return new_densities

    # ── AbstractEquilibriumSolver interface ──────────────────────────────────

    def solve_step(
        self, state: SystemState
    ) -> Tuple[SystemState, float, float]:
        """One Gummel iteration. Returns (new_state, err_phi, err_rho)."""
        old_phi  = state.potential
        old_rhos = {n: r for n, r in state.densities.items()}

        # 1. Poisson
        phi_new = self._solve_poisson(state)
        phi_new = relaxation_update(phi_new, old_phi, self.lambda_potential)
        # Clamp potential to prevent Slotboom overflow.  During early
        # iterations the unscreened fixed charge can push |φ| >> 50 kT/e,
        # which freezes the density update (forward & inverse exp cancel).
        # As the density screens the charge, φ stays within bounds naturally.
        if self.max_potential is not None:
            phi_new = jnp.clip(phi_new, -self.max_potential, self.max_potential)
        state = eqx.tree_at(lambda s: s.potential, state, phi_new)

        # 2. Chemical potentials (updated potential, current densities).
        # Compute components once per species; derive mu_ex_all from them to
        # avoid computing weighted densities twice per iteration.
        chem_pots_full = {}
        mu_ex_all = {}
        for sp in self.species:
            comps = self.functional.chemical_potential_components(state, sp.name)
            chem_pots_full[sp.name] = comps
            mu_ex_all[sp.name] = (
                comps["hard_sphere"]
                + comps["electrostatic_corr"]
                + comps["short_range"]
            )
        mu_ex_all = self._add_external_potential(mu_ex_all)
        state = eqx.tree_at(lambda s: s.chemical_potentials, state, chem_pots_full)

        # 3. Nernst-Planck (CG solve)
        new_densities = self._solve_nernst_planck(state, mu_ex_all)

        # 4. Relaxation
        for name in new_densities:
            new_densities[name] = relaxation_update(
                new_densities[name], old_rhos[name], self.lambda_density
            )

        state = eqx.tree_at(lambda s: s.densities, state, new_densities)
        state = eqx.tree_at(lambda s: s.iteration, state, state.iteration + 1)

        # 5. Convergence errors
        err_phi = float(
            jnp.linalg.norm(phi_new - old_phi) / (jnp.linalg.norm(old_phi) + 1e-30)
        )
        err_rho = max(
            float(
                jnp.linalg.norm(new_densities[n] - old_rhos[n])
                / (jnp.linalg.norm(old_rhos[n]) + 1e-30)
            )
            for n in new_densities
        )

        return state, err_phi, err_rho

    def solve(
        self,
        initial_state: Optional[SystemState] = None,
        temperature: float = 300.0,
        dielectric: float = 16.6,
    ) -> SimulationResult:
        """Run Gummel iteration to convergence."""
        if initial_state is None:
            initial_state = SystemState.initialize(
                self.grid, self.species, temperature, dielectric
            )

        state = initial_state
        history = {"iteration": [], "error_potential": [], "error_density": []}
        t0 = time.time()

        # Anderson acceleration history (empty when disabled)
        m_aa = int(self.config.anderson_depth)
        g_hist: list = []   # g(x_k) vectors (Gummel output as numpy)
        f_hist: list = []   # residual f_k = g(x_k) - x_k vectors

        for it in range(self.config.max_iterations):
            gummel_state, err_phi, err_rho = self.solve_step(state)

            if m_aa >= 2:
                x_k = self._state_to_vec(state)
                g_k = self._state_to_vec(gummel_state)
                f_k = g_k - x_k
                g_hist.append(g_k)
                f_hist.append(f_k)
                if len(g_hist) > m_aa:
                    g_hist.pop(0)
                    f_hist.pop(0)
                x_aa = self._anderson_mix(g_hist, f_hist)
                beta = float(self.config.anderson_damping)
                if beta < 1.0:
                    x_new = x_k + beta * (x_aa - x_k)
                else:
                    x_new = x_aa
                state = self._vec_to_state(x_new, gummel_state)
            else:
                state = gummel_state

            if self.config.verbose and it % 10 == 0:
                aa_tag = f"  AA({m_aa})" if m_aa >= 2 else ""
                print(
                    f"  iter {it:4d}: err_φ={err_phi:.2e}  err_ρ={err_rho:.2e}{aa_tag}",
                    flush=True,
                )

            if self.config.save_history and it % self.config.history_interval == 0:
                history["iteration"].append(it)
                history["error_potential"].append(err_phi)
                history["error_density"].append(err_rho)

            import math
            if math.isnan(err_phi) or math.isnan(err_rho):
                if self.config.verbose:
                    print(
                        f"  NaN detected at iter {it} — stopping early",
                        flush=True,
                    )
                break

            if (
                err_phi < self.config.tolerance_potential
                and err_rho < self.config.tolerance_density
            ):
                state = eqx.tree_at(lambda s: s.converged, state, True)
                if self.config.verbose:
                    print(
                        f"  Converged at iter {it + 1} "
                        f"({time.time() - t0:.1f}s)",
                        flush=True,
                    )
                break
        else:
            if self.config.verbose:
                print(
                    f"  Warning: did not converge in "
                    f"{self.config.max_iterations} iterations"
                )

        hist = (
            {k: jnp.array(v) for k, v in history.items()}
            if self.config.save_history
            else None
        )

        # Compute flux-integral conductivity (Meng 2014 Eq. 6).
        # Requires knowing the applied voltage; derive it from potential BCs.
        conductivity = None
        if self.potential_bc is not None:
            v_low = self.potential_bc.get("y_low", jnp.zeros(()))
            v_high = self.potential_bc.get("y_high", jnp.zeros(()))
            from ionax.core.constants import BOLTZMANN_CONSTANT, ELEMENTARY_CHARGE
            kT_eV = BOLTZMANN_CONSTANT * state.temperature / ELEMENTARY_CHARGE
            v_applied = float(jnp.mean(v_high - v_low)) * kT_eV  # reduced → V
            if abs(v_applied) > 1e-12:
                conductivity = self.compute_conductivity(state, v_applied)

        return SimulationResult(final_state=state, history=hist, conductivity=conductivity)

    def compute_flux(
        self, state: SystemState
    ) -> Dict[str, Tuple[Array, Array, Array]]:
        """
        Compute ion flux J for each species.

        When use_slotboom is True, uses the Slotboom representation:
            J = -D̄ ∇ρ̄
        where D̄ = D exp(-(zφ + μ_ex)) and ρ̄ = ρ exp(zφ + μ_ex).
        This avoids catastrophic cancellation between ∇ρ and ρ∇V that
        occurs in the drift-diffusion form at large potentials.

        Otherwise uses the standard drift-diffusion form:
            J = -D (∇ρ + ρ ∇(zφ + μ_ex))
        """
        mu_ex_all = self._add_external_potential(
            self.functional.all_chemical_potentials(state)
        )
        fluxes = {}

        for sp in self.species:
            rho   = state.densities[sp.name]
            mu_ex = mu_ex_all[sp.name]
            phi   = state.potential
            D = sp.diffusion_coeff  # cm²/s

            if self.use_slotboom:
                D_bar = slotboom_diffusion_coeff(D, phi, mu_ex, sp.valence)
                rho_bar = slotboom_transform(rho, phi, mu_ex, sp.valence)

                # x and z: periodic (correct)
                grad_x = (jnp.roll(rho_bar, -1, axis=0) - jnp.roll(rho_bar, 1, axis=0)) / (2 * self.grid.dx)
                grad_z = (jnp.roll(rho_bar, -1, axis=2) - jnp.roll(rho_bar, 1, axis=2)) / (2 * self.grid.dz)

                # y: Dirichlet — compute BCs in Slotboom space (same logic as
                # _solve_nernst_planck) and use them as ghost cells at j=-1 and j=ny.
                # This prevents the O(ny) periodic-wrap artifact at j=0 and j=ny-1
                # that otherwise dominates and corrupts the mean flux.
                rho_bar_low, rho_bar_high = self._rho_bar_bc(
                    sp.bulk_density, phi, mu_ex, sp.valence
                )
                if self.density_bc is not None and sp.name in self.density_bc:
                    bc = self.density_bc[sp.name]
                    if "y_low" in bc:
                        rho_bar_low = bc["y_low"] * jnp.exp(jnp.clip(
                            sp.valence * phi[:, 0, :] + mu_ex[:, 0, :], -50.0, 50.0
                        ))
                    if "y_high" in bc:
                        rho_bar_high = bc["y_high"] * jnp.exp(jnp.clip(
                            sp.valence * phi[:, -1, :] + mu_ex[:, -1, :], -50.0, 50.0
                        ))

                grad_y = (jnp.roll(rho_bar, -1, axis=1) - jnp.roll(rho_bar, 1, axis=1)) / (2 * self.grid.dy)
                grad_y = grad_y.at[:, 0, :].set((rho_bar[:, 1, :] - rho_bar_low) / (2 * self.grid.dy))
                grad_y = grad_y.at[:, -1, :].set((rho_bar_high - rho_bar[:, -2, :]) / (2 * self.grid.dy))

                Jx = -D_bar * grad_x
                Jy = -D_bar * grad_y
                Jz = -D_bar * grad_z
            else:
                mu_elec_ex = sp.valence * phi + mu_ex
                grad_rho = gradient_central(
                    rho, self.grid.dx, self.grid.dy, self.grid.dz
                )
                grad_elec_ex = gradient_central(
                    mu_elec_ex, self.grid.dx, self.grid.dy, self.grid.dz
                )
                Jx = -D * (grad_rho[0] + rho * grad_elec_ex[0])
                Jy = -D * (grad_rho[1] + rho * grad_elec_ex[1])
                Jz = -D * (grad_rho[2] + rho * grad_elec_ex[2])

            fluxes[sp.name] = (Jx, Jy, Jz)

        return fluxes
