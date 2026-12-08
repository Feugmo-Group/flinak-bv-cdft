"""
Anderson-accelerated Gummel solver for PNP-cDFT.

Anderson acceleration (DIIS / Pulay mixing) applied to the Gummel fixed-point
iteration.  Same cost per iteration as plain Gummel, but dramatically improves
convergence for strongly coupled problems where Gummel oscillates.

Key design: the Gummel sub-step uses NO relaxation (λ_φ = λ_ρ = 1).  Anderson
handles the damping/mixing automatically by solving the least-squares problem.

Reference: Walker & Ni (2011), SIAM J. Numer. Anal. 49(4), 1715-1735.
"""

import time
from typing import Dict, Optional, Tuple

import numpy as np
import jax.numpy as jnp
import equinox as eqx
from jaxtyping import Array, Float

from ionax.core.state import Grid, Species, SystemState, SimulationResult
from ionax.core.constants import bjerrum_length, ELEMENTARY_CHARGE
from ionax.cdft.fmt import FMTVariant
from ionax.cdft.functional import TotalExcessFreeEnergy
from ionax.numerics.convolution import (
    build_poisson_kernel,
    solve_poisson_fft,
    solve_poisson_dirichlet_y,
    gradient_central,
    relaxation_update,
)
from ionax.numerics.linear_solvers import solve_np_scharfetter_gummel
from ionax.solvers.base import AbstractEquilibriumSolver, SolverConfig


class AndersonGummelSolver(AbstractEquilibriumSolver):
    """
    Gummel iteration with Anderson acceleration (DIIS mixing).

    Each iteration:
      1. Apply full-step Gummel (no relaxation): Poisson → cDFT → SG NP
      2. Compute residual f_k = G(x_k) - x_k
      3. Anderson mixing: find optimal combination of last m iterates
      4. Update state with mixed iterate

    Parameters:
        anderson_depth: Number of previous iterates to store (m=5-10 typical).
        anderson_beta: Step-size damping applied to the Anderson update.
            1.0 = full step, 0.5 = half step.  Start with 1.0 for well-behaved
            problems; reduce to 0.3-0.5 if diverging.
        anderson_regularization: Tikhonov regularization for the LS problem.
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
        # NP solver settings
        np_cg_maxiter: int = 400,
        np_cg_tol: float = 1e-8,
        max_potential: float = 80.0,
        # Inner Gummel relaxation (moderate damping for stability)
        lambda_potential: float = 0.3,
        lambda_density: float = 0.5,
        # Anderson settings
        anderson_depth: int = 8,
        anderson_beta: float = 1.0,
        anderson_regularization: float = 1e-10,
    ):
        self.grid = grid
        self.species = species
        self.config = config or SolverConfig()
        self.np_cg_maxiter = np_cg_maxiter
        self.np_cg_tol = np_cg_tol
        self.max_potential = max_potential
        self.lambda_potential = lambda_potential
        self.lambda_density = lambda_density
        self.anderson_depth = anderson_depth
        self.anderson_beta = anderson_beta
        self.anderson_regularization = anderson_regularization

        # cDFT functional
        self.functional = TotalExcessFreeEnergy(
            species, grid, fmt_variant=fmt_variant, well_depths=well_depths,
            lattice_densities=lattice_densities,
        )

        # Poisson kernel
        self.poisson_kernel = build_poisson_kernel(
            grid.nx, grid.ny, grid.nz, grid.lx, grid.ly, grid.lz
        )

        # BCs
        self.potential_bc = potential_bc
        self.density_bc = density_bc
        self.fixed_charge = (
            fixed_charge if fixed_charge is not None else jnp.zeros(grid.shape)
        )

    # ── Full-step Gummel map (no relaxation) ────────────────────────────────

    def _gummel_map(self, state: SystemState) -> SystemState:
        """
        One Gummel step with moderate relaxation:
          1. Solve Poisson for φ, relax: φ ← λ_φ φ_new + (1-λ_φ) φ_old
          2. Compute μ_ex via cDFT
          3. Solve NP via SG, relax: ρ ← λ_ρ ρ_new + (1-λ_ρ) ρ_old

        Moderate relaxation prevents extreme outputs that destabilize Anderson.
        Anderson then accelerates the sequence of damped iterates.
        """
        old_phi = state.potential
        old_densities = {sp.name: state.densities[sp.name] for sp in self.species}

        # --- Poisson ---
        charge = self.fixed_charge
        for sp in self.species:
            charge = charge + sp.valence * state.densities[sp.name]
        l_B = bjerrum_length(state.temperature, state.dielectric)
        rhs = 4.0 * jnp.pi * l_B * charge

        if self.potential_bc is not None and "y_low" in self.potential_bc:
            phi_new = solve_poisson_dirichlet_y(
                rhs,
                dx=self.grid.dx, dy=self.grid.dy, dz=self.grid.dz,
                phi_y_low=self.potential_bc["y_low"],
                phi_y_high=self.potential_bc.get(
                    "y_high", jnp.zeros_like(self.potential_bc["y_low"])
                ),
            )
        else:
            phi_new = solve_poisson_fft(rhs, self.poisson_kernel)
            if self.potential_bc is not None:
                if "y_low" in self.potential_bc:
                    phi_new = phi_new.at[:, 0, :].set(self.potential_bc["y_low"])
                if "y_high" in self.potential_bc:
                    phi_new = phi_new.at[:, -1, :].set(self.potential_bc["y_high"])

        # Relax potential
        phi_new = self.lambda_potential * phi_new + (1.0 - self.lambda_potential) * old_phi

        # Clamp potential
        if self.max_potential is not None:
            phi_new = jnp.clip(phi_new, -self.max_potential, self.max_potential)

        state = eqx.tree_at(lambda s: s.potential, state, phi_new)

        # --- cDFT chemical potentials ---
        mu_ex_all = {}
        for sp in self.species:
            comps = self.functional.chemical_potential_components(state, sp.name)
            mu_ex_all[sp.name] = (
                comps["hard_sphere"] + comps["electrostatic_corr"] + comps["short_range"]
            )

        # --- NP solve (SG, full step) ---
        new_densities = {}
        for sp in self.species:
            mu_ex = mu_ex_all[sp.name]
            rho = state.densities[sp.name]
            V = sp.valence * phi_new + mu_ex

            rho_bc_low = jnp.ones_like(phi_new[:, 0, :]) * sp.bulk_density
            rho_bc_high = jnp.ones_like(phi_new[:, 0, :]) * sp.bulk_density
            if self.density_bc is not None and sp.name in self.density_bc:
                bc = self.density_bc[sp.name]
                if "y_low" in bc:
                    rho_bc_low = bc["y_low"]
                if "y_high" in bc:
                    rho_bc_high = bc["y_high"]

            rho_new = solve_np_scharfetter_gummel(
                rho_init=rho, V=V, D=sp.diffusion_coeff,
                bc_y_low=rho_bc_low, bc_y_high=rho_bc_high,
                dx=self.grid.dx, dy=self.grid.dy, dz=self.grid.dz,
                maxiter=self.np_cg_maxiter, tol=self.np_cg_tol,
            )
            # Relax density
            rho_new = self.lambda_density * rho_new + (1.0 - self.lambda_density) * old_densities[sp.name]
            rho_new = jnp.maximum(rho_new, 1e-30)
            new_densities[sp.name] = rho_new

        state = eqx.tree_at(lambda s: s.densities, state, new_densities)
        return state

    # ── Pack/unpack ─────────────────────────────────────────────────────────

    def _pack(self, state: SystemState) -> np.ndarray:
        parts = [np.asarray(state.potential.ravel())]
        for sp in self.species:
            parts.append(np.asarray(state.densities[sp.name].ravel()))
        return np.concatenate(parts)

    def _unpack(self, x: np.ndarray, template: SystemState) -> SystemState:
        n = self.grid.nx * self.grid.ny * self.grid.nz
        shape = self.grid.shape

        phi = jnp.array(x[:n]).reshape(shape)
        if self.max_potential is not None:
            phi = jnp.clip(phi, -self.max_potential, self.max_potential)
        if self.potential_bc is not None:
            if "y_low" in self.potential_bc:
                phi = phi.at[:, 0, :].set(self.potential_bc["y_low"])
            if "y_high" in self.potential_bc:
                phi = phi.at[:, -1, :].set(self.potential_bc["y_high"])

        densities = {}
        offset = n
        for sp in self.species:
            rho = jnp.array(x[offset:offset + n]).reshape(shape)
            rho = jnp.maximum(rho, 1e-30)
            if self.density_bc is not None and sp.name in self.density_bc:
                bc = self.density_bc[sp.name]
                if "y_low" in bc:
                    rho = rho.at[:, 0, :].set(bc["y_low"])
                if "y_high" in bc:
                    rho = rho.at[:, -1, :].set(bc["y_high"])
            densities[sp.name] = rho
            offset += n

        state = eqx.tree_at(lambda s: s.potential, template, phi)
        state = eqx.tree_at(lambda s: s.densities, state, densities)
        return state

    # ── Anderson mixing ─────────────────────────────────────────────────────

    def _anderson_mix(
        self,
        x_hist: list,   # [x_{k-m}, ..., x_k]
        gx_hist: list,  # [G(x_{k-m}), ..., G(x_k)]
    ) -> np.ndarray:
        """
        Type-I Anderson acceleration:
            f_i = G(x_i) - x_i  (residuals)
            α = argmin ||Σ αᵢ fᵢ||²  s.t. Σ αᵢ = 1
            x_{k+1} = Σ αᵢ [x_i + β f_i]
                     = Σ αᵢ [(1-β) x_i + β G(x_i)]
        """
        m = len(x_hist)

        # Build residuals
        F = np.column_stack([gx_hist[i] - x_hist[i] for i in range(m)])  # (n, m)

        if m == 1:
            return x_hist[0] + self.anderson_beta * F[:, 0]

        # Solve constrained LS: min ||Fα||² s.t. 1ᵀα = 1
        FtF = F.T @ F + self.anderson_regularization * np.eye(m)

        # KKT system
        A = np.zeros((m + 1, m + 1))
        A[:m, :m] = FtF
        A[:m, m] = 1.0
        A[m, :m] = 1.0
        b = np.zeros(m + 1)
        b[m] = 1.0

        try:
            sol = np.linalg.solve(A, b)
            alpha = sol[:m]
        except np.linalg.LinAlgError:
            alpha = np.ones(m) / m

        # Accelerated iterate
        x_new = np.zeros_like(x_hist[0])
        for i in range(m):
            x_new += alpha[i] * ((1.0 - self.anderson_beta) * x_hist[i]
                                  + self.anderson_beta * gx_hist[i])

        return x_new

    # ── Solver interface ────────────────────────────────────────────────────

    def solve_step(self, state: SystemState) -> Tuple[SystemState, float, float]:
        """One Gummel step (for compatibility). No Anderson acceleration."""
        old_phi = state.potential
        old_rhos = {n: r for n, r in state.densities.items()}

        state = self._gummel_map(state)
        state = eqx.tree_at(lambda s: s.iteration, state, state.iteration + 1)

        err_phi = float(
            jnp.linalg.norm(state.potential - old_phi)
            / (jnp.linalg.norm(old_phi) + 1e-30)
        )
        err_rho = max(
            float(
                jnp.linalg.norm(state.densities[n] - old_rhos[n])
                / (jnp.linalg.norm(old_rhos[n]) + 1e-30)
            )
            for n in state.densities
        )
        return state, err_phi, err_rho

    def solve(
        self,
        initial_state: Optional[SystemState] = None,
        temperature: float = 300.0,
        dielectric: float = 16.6,
    ) -> SimulationResult:
        """Run Anderson-accelerated Gummel to convergence."""
        if initial_state is None:
            initial_state = SystemState.initialize(
                self.grid, self.species, temperature, dielectric
            )

        state = initial_state
        history = {"iteration": [], "error_potential": [], "error_density": []}
        t0 = time.time()

        x_hist = []   # Previous iterates x_k
        gx_hist = []  # Gummel outputs G(x_k)

        for it in range(self.config.max_iterations):
            t_iter = time.time()

            x_k = self._pack(state)

            # Full-step Gummel: G(x_k)
            state_gummel = self._gummel_map(state)
            gx_k = self._pack(state_gummel)

            # Store history
            x_hist.append(x_k)
            gx_hist.append(gx_k)
            if len(x_hist) > self.anderson_depth:
                x_hist.pop(0)
                gx_hist.pop(0)

            # Anderson mixing
            x_new = self._anderson_mix(x_hist, gx_hist)
            state_new = self._unpack(x_new, state)

            # Compute convergence errors from actual state change
            err_phi = float(
                jnp.linalg.norm(state_new.potential - state.potential)
                / (jnp.linalg.norm(state.potential) + 1e-30)
            )
            err_rho = max(
                float(
                    jnp.linalg.norm(state_new.densities[sp.name] - state.densities[sp.name])
                    / (jnp.linalg.norm(state.densities[sp.name]) + 1e-30)
                )
                for sp in self.species
            )

            # Also compute residual norm for diagnostics
            f_norm = float(np.linalg.norm(gx_k - x_k))

            state = state_new
            state = eqx.tree_at(lambda s: s.iteration, state, it + 1)

            dt = time.time() - t_iter

            if self.config.verbose and (it < 20 or it % 10 == 0):
                phi = state.potential
                rho0 = state.densities[self.species[0].name]
                print(
                    f"  iter {it:4d}: err_φ={err_phi:.2e}  err_ρ={err_rho:.2e}  "
                    f"|f|={f_norm:.2e}  "
                    f"φ=[{float(phi.min()):.1f}, {float(phi.max()):.1f}]  "
                    f"ρ=[{float(rho0.min()):.2e}, {float(rho0.max()):.2e}]  "
                    f"({dt:.1f}s)",
                    flush=True,
                )

            if self.config.save_history and it % self.config.history_interval == 0:
                history["iteration"].append(it)
                history["error_potential"].append(err_phi)
                history["error_density"].append(err_rho)

            if (
                err_phi < self.config.tolerance_potential
                and err_rho < self.config.tolerance_density
            ):
                state = eqx.tree_at(lambda s: s.converged, state, True)
                if self.config.verbose:
                    print(
                        f"  Converged at iter {it + 1} "
                        f"({time.time() - t0:.1f}s)"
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

        # Conductivity
        conductivity = None
        if self.potential_bc is not None:
            v_low = self.potential_bc.get("y_low", jnp.zeros(()))
            v_high = self.potential_bc.get("y_high", jnp.zeros(()))
            from ionax.core.constants import BOLTZMANN_CONSTANT
            kT_eV = BOLTZMANN_CONSTANT * state.temperature / ELEMENTARY_CHARGE
            v_applied = float(jnp.mean(v_high - v_low)) * kT_eV
            if abs(v_applied) > 1e-12:
                conductivity = self.compute_conductivity(state, v_applied)

        return SimulationResult(final_state=state, history=hist, conductivity=conductivity)

    def compute_flux(
        self, state: SystemState,
    ) -> Dict[str, Tuple[Array, Array, Array]]:
        """Compute J_i = -D_i (∇ρ_i + ρ_i ∇(zᵢφ + μᵢ^ex))"""
        mu_ex_all = self.functional.all_chemical_potentials(state)
        fluxes = {}
        for sp in self.species:
            rho = state.densities[sp.name]
            mu_ex = mu_ex_all[sp.name]
            mu_elec_ex = sp.valence * state.potential + mu_ex
            grad_rho = gradient_central(rho, self.grid.dx, self.grid.dy, self.grid.dz)
            grad_elec_ex = gradient_central(mu_elec_ex, self.grid.dx, self.grid.dy, self.grid.dz)
            D = sp.diffusion_coeff
            Jx = -D * (grad_rho[0] + rho * grad_elec_ex[0])
            Jy = -D * (grad_rho[1] + rho * grad_elec_ex[1])
            Jz = -D * (grad_rho[2] + rho * grad_elec_ex[2])
            fluxes[sp.name] = (Jx, Jy, Jz)
        return fluxes
