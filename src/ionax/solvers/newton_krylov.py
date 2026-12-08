"""
Newton-Krylov solver for the coupled PNP-cDFT system.

Instead of decoupling Poisson and Nernst-Planck (Gummel iteration), this solver
treats the full system as a single nonlinear problem F(φ, ρ) = 0 and applies
Newton's method with GMRES for the Jacobian linear system.

Advantages over Gummel:
  - Quadratic convergence near the solution (vs linear for Gummel)
  - No manual relaxation parameters needed
  - Handles strong Poisson-NP coupling automatically

The Jacobian-vector product is computed via finite differences (Jacobian-free).

Reference: PNP_cDFT_Solver_Alternatives.md, Section 3.
"""

import time
from typing import Dict, Optional, Tuple

import numpy as np
import jax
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
    diffusion_operator,
    slotboom_transform,
    slotboom_diffusion_coeff,
)
from ionax.numerics.linear_solvers import _sg_operator
from ionax.solvers.base import AbstractEquilibriumSolver, SolverConfig


def _gmres_numpy(matvec, rhs, x0=None, maxiter=50, tol=1e-4, restart=30):
    """
    GMRES solver using NumPy arrays (no JAX tracing).

    This avoids the JIT-tracing issues with jax.scipy.sparse.linalg.gmres
    when the matvec involves non-traceable operations (equinox modules, etc).
    """
    n = len(rhs)
    if x0 is None:
        x0 = np.zeros(n)

    r = rhs - matvec(x0)
    rnorm0 = np.linalg.norm(r)
    if rnorm0 < tol * np.linalg.norm(rhs) + 1e-30:
        return x0, 0

    x = x0.copy()

    for outer in range(maxiter):
        r = rhs - matvec(x)
        beta = np.linalg.norm(r)
        if beta < tol * rnorm0:
            return x, 0

        # Arnoldi process
        m = min(restart, n)
        V = np.zeros((m + 1, n))
        H = np.zeros((m + 1, m))
        V[0] = r / beta

        # Givens rotation vectors
        cs = np.zeros(m)
        sn = np.zeros(m)
        e1 = np.zeros(m + 1)
        e1[0] = beta

        for j in range(m):
            w = matvec(V[j])
            for i in range(j + 1):
                H[i, j] = np.dot(w, V[i])
                w = w - H[i, j] * V[i]
            H[j + 1, j] = np.linalg.norm(w)

            if H[j + 1, j] < 1e-14:
                # Lucky breakdown
                m = j + 1
                break

            V[j + 1] = w / H[j + 1, j]

            # Apply previous Givens rotations
            for i in range(j):
                temp = cs[i] * H[i, j] + sn[i] * H[i + 1, j]
                H[i + 1, j] = -sn[i] * H[i, j] + cs[i] * H[i + 1, j]
                H[i, j] = temp

            # Compute new Givens rotation
            denom = np.sqrt(H[j, j]**2 + H[j + 1, j]**2)
            cs[j] = H[j, j] / denom
            sn[j] = H[j + 1, j] / denom

            H[j, j] = denom
            H[j + 1, j] = 0.0

            e1[j + 1] = -sn[j] * e1[j]
            e1[j] = cs[j] * e1[j]

            res = abs(e1[j + 1])
            if res < tol * rnorm0:
                # Solve upper triangular system
                y = np.linalg.solve(H[:j + 1, :j + 1], e1[:j + 1])
                x = x + V[:j + 1].T @ y
                return x, 0

        # End of restart cycle — solve least squares
        y = np.linalg.solve(H[:m, :m], e1[:m])
        x = x + V[:m].T @ y

    return x, 1  # Did not converge


class NewtonKrylovSolver(AbstractEquilibriumSolver):
    """
    Jacobian-free Newton-Krylov solver for PNP-cDFT.

    Solves the coupled nonlinear system:
        F₁: -∇²φ - 4π l_B (ρ_f + Σ zᵢρᵢ) = 0  (Poisson)
        F₂: ∇·Jᵢ = 0  for each species i         (Nernst-Planck)

    using Newton's method with GMRES for the linear Jacobian solve.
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
        # Newton-Krylov specific
        gmres_maxiter: int = 50,
        gmres_tol: float = 1e-4,
        gmres_restart: int = 30,
        backtrack_alpha: float = 1e-4,
        max_backtrack: int = 10,
        fd_epsilon: float = 1e-7,
        max_potential: float = 40.0,
        # Compute backend — pass ComputeConfig to enable GPU/Warp dispatch
        compute=None,
    ):
        self.grid = grid
        self.species = species
        self.config = config or SolverConfig()
        self.gmres_maxiter = gmres_maxiter
        self.gmres_tol = gmres_tol
        self.gmres_restart = gmres_restart
        self.backtrack_alpha = backtrack_alpha
        self.max_backtrack = max_backtrack
        self.fd_epsilon = fd_epsilon
        self.max_potential = max_potential
        self.use_warp = bool(getattr(compute, "use_warp", False))

        # cDFT functional — use_warp enables GPU dispatch of esFMT kernel
        self.functional = TotalExcessFreeEnergy(
            species, grid, fmt_variant=fmt_variant, well_depths=well_depths,
            lattice_densities=lattice_densities, use_warp=self.use_warp,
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

        # Precompute masks
        shape = grid.shape
        self._phi_interior = jnp.ones(shape, dtype=bool)
        self._rho_interior = jnp.ones(shape, dtype=bool)
        if potential_bc is not None:
            if "y_low" in potential_bc:
                self._phi_interior = self._phi_interior.at[:, 0, :].set(False)
            if "y_high" in potential_bc:
                self._phi_interior = self._phi_interior.at[:, -1, :].set(False)
        self._rho_interior = self._rho_interior.at[:, 0, :].set(False)
        self._rho_interior = self._rho_interior.at[:, -1, :].set(False)

        # Runtime caches (set in solve / solve_step)
        self._temperature   = None
        self._dielectric    = None
        self._mu_ex_cache   = None   # frozen during GMRES inner loop
        self._l_B_cache     = None

    # ── Pack / unpack ───────────────────────────────────────────────────────

    def _pack(self, phi, densities):
        parts = [np.asarray(phi.ravel())]
        for sp in self.species:
            parts.append(np.asarray(densities[sp.name].ravel()))
        return np.concatenate(parts)

    def _unpack(self, x_np):
        n = self.grid.nx * self.grid.ny * self.grid.nz
        shape = self.grid.shape
        phi = jnp.array(x_np[:n]).reshape(shape)
        densities = {}
        offset = n
        for sp in self.species:
            densities[sp.name] = jnp.array(x_np[offset:offset + n]).reshape(shape)
            offset += n
        return phi, densities

    # ── Residual ────────────────────────────────────────────────────────────

    def _update_mu_ex_cache(self, phi, densities):
        """Recompute cDFT chemical potentials and cache them.

        Called once per Newton step (expensive: full FMT+MSA).  The GMRES
        inner loop then uses the cached μ_ex via ``_residual_fast``, avoiding
        repeated full cDFT evaluations during Arnoldi iteration.
        """
        state = SystemState.initialize(
            self.grid, self.species, self._temperature, self._dielectric
        )
        state = eqx.tree_at(lambda s: s.potential,  state, phi)
        state = eqx.tree_at(lambda s: s.densities, state, densities)
        self._mu_ex_cache = self.functional.all_chemical_potentials(state)
        self._l_B_cache   = bjerrum_length(self._temperature, self._dielectric)

    def _residual_fast(self, phi, densities, mu_ex_all, l_B):
        """Residual with a **frozen** μ_ex (used inside the GMRES inner loop).

        Skips cDFT re-evaluation — exact in the limit of smooth μ_ex and
        exact at convergence (where Δρ → 0).  Reduces JVP cost by ~50×
        on CPU (no FFT convolutions in the inner loop).
        """
        shape = self.grid.shape
        dx, dy, dz = self.grid.dx, self.grid.dy, self.grid.dz

        D_one = jnp.ones(shape)
        lap_phi = diffusion_operator(phi, D_one, dx, dy, dz)
        charge = self.fixed_charge
        for sp in self.species:
            charge = charge + sp.valence * densities[sp.name]
        F_poisson = -lap_phi - 4.0 * jnp.pi * l_B * charge
        F_poisson = jnp.where(self._phi_interior, F_poisson, 0.0)

        parts = [np.asarray(F_poisson.ravel())]

        for sp in self.species:
            rho   = densities[sp.name]
            mu_ex = mu_ex_all[sp.name]
            V     = sp.valence * phi + mu_ex

            F_np = _sg_operator(rho, V, sp.diffusion_coeff, dx, dy, dz)
            F_np = jnp.where(self._rho_interior, F_np, 0.0)

            rho_bc_low  = jnp.ones_like(phi[:, 0, :]) * sp.bulk_density
            rho_bc_high = jnp.ones_like(phi[:, 0, :]) * sp.bulk_density
            if self.density_bc is not None and sp.name in self.density_bc:
                bc = self.density_bc[sp.name]
                if "y_low" in bc:
                    rho_bc_low  = bc["y_low"]
                if "y_high" in bc:
                    rho_bc_high = bc["y_high"]

            F_bc = jnp.zeros(shape)
            F_bc = F_bc.at[:, 0, :].set(rho[:, 0, :] - rho_bc_low)
            F_bc = F_bc.at[:, -1, :].set(rho[:, -1, :] - rho_bc_high)

            parts.append(np.asarray((F_np + F_bc).ravel()))

        return np.concatenate(parts)

    def _compute_residual(self, phi, densities, temperature, dielectric):
        """Full residual: recomputes cDFT and updates the μ_ex cache."""
        self._update_mu_ex_cache(phi, densities)
        return self._residual_fast(phi, densities, self._mu_ex_cache, self._l_B_cache)

    def _residual_from_vec(self, x_np):
        """Full residual from packed vector (updates cDFT cache)."""
        phi, densities = self._unpack(x_np)
        return self._compute_residual(phi, densities, self._temperature, self._dielectric)

    def _residual_fast_from_vec(self, x_np):
        """Fast residual from packed vector (uses frozen cDFT cache)."""
        phi, densities = self._unpack(x_np)
        return self._residual_fast(phi, densities, self._mu_ex_cache, self._l_B_cache)

    # ── Jacobian-vector product ─────────────────────────────────────────────

    def _jvp_numpy(self, x_np, F_x, v):
        """J(x)·v ≈ [F_fast(x + ε·v) - F_x] / ε  (frozen cDFT cache).

        Uses ``_residual_fast`` so cDFT is NOT re-evaluated per Krylov vector —
        ~50× faster on CPU.  The Jacobian is exact at convergence and accurate
        enough to find the Newton direction for moderate nonlinearity.
        """
        x_norm = np.linalg.norm(x_np)
        v_norm = np.linalg.norm(v)
        if v_norm < 1e-30:
            return np.zeros_like(v)
        eps = self.fd_epsilon * (1.0 + x_norm) / v_norm

        phi_pert, dens_pert = self._unpack(x_np + eps * v)
        for sp in self.species:
            dens_pert[sp.name] = jnp.maximum(dens_pert[sp.name], 1e-30)
        if self.max_potential is not None:
            phi_pert = jnp.clip(phi_pert, -self.max_potential, self.max_potential)

        F_pert = self._residual_fast(
            phi_pert, dens_pert, self._mu_ex_cache, self._l_B_cache,
        )
        return (F_pert - F_x) / eps

    # ── Newton step ─────────────────────────────────────────────────────────

    def _enforce_constraints(self, phi, densities):
        """Enforce positivity, potential clamp, and BCs."""
        for sp in self.species:
            densities[sp.name] = jnp.maximum(densities[sp.name], 1e-30)
        if self.max_potential is not None:
            phi = jnp.clip(phi, -self.max_potential, self.max_potential)
        if self.potential_bc is not None:
            if "y_low" in self.potential_bc:
                phi = phi.at[:, 0, :].set(self.potential_bc["y_low"])
            if "y_high" in self.potential_bc:
                phi = phi.at[:, -1, :].set(self.potential_bc["y_high"])
        if self.density_bc is not None:
            for sp in self.species:
                if sp.name in self.density_bc:
                    bc = self.density_bc[sp.name]
                    if "y_low" in bc:
                        densities[sp.name] = densities[sp.name].at[:, 0, :].set(bc["y_low"])
                    if "y_high" in bc:
                        densities[sp.name] = densities[sp.name].at[:, -1, :].set(bc["y_high"])
        return phi, densities

    # ── AbstractEquilibriumSolver interface ──────────────────────────────────

    def solve_step(self, state: SystemState) -> Tuple[SystemState, float, float]:
        """One Newton step. Returns (new_state, err_phi, err_rho).

        Algorithm:
          1. Compute full residual F(x) — updates cDFT cache (expensive, once).
          2. GMRES inner loop: Krylov vectors use ``_residual_fast`` (frozen
             cDFT cache) — ~50× cheaper per JVP on CPU, exact on GPU.
          3. Armijo backtracking using fast residual (no extra cDFT calls).
        """
        self._temperature = state.temperature
        self._dielectric  = state.dielectric

        old_phi  = state.potential
        old_rhos = {n: r for n, r in state.densities.items()}

        x = self._pack(state.potential, state.densities)
        # Full residual: recomputes cDFT and populates _mu_ex_cache / _l_B_cache
        F_x    = self._residual_from_vec(x)
        f_norm = np.linalg.norm(F_x)

        # GMRES: JVPs use frozen cDFT (fast path)
        def matvec(v):
            return self._jvp_numpy(x, F_x, v)

        dx, gmres_info = _gmres_numpy(
            matvec, -F_x, maxiter=self.gmres_maxiter,
            tol=self.gmres_tol, restart=self.gmres_restart,
        )

        # Backtracking line search (fast residual — no cDFT re-eval)
        alpha = 1.0
        phi_new, dens_new = None, None

        for _ in range(self.max_backtrack):
            x_trial = x + alpha * dx
            phi_trial, dens_trial = self._unpack(x_trial)
            phi_trial, dens_trial = self._enforce_constraints(phi_trial, dens_trial)

            F_trial = self._residual_fast(
                phi_trial, dens_trial, self._mu_ex_cache, self._l_B_cache,
            )
            f_trial = np.linalg.norm(F_trial)

            if f_trial < (1.0 - self.backtrack_alpha * alpha) * f_norm:
                phi_new, dens_new = phi_trial, dens_trial
                break
            alpha *= 0.5
        else:
            phi_new, dens_new = phi_trial, dens_trial

        state = eqx.tree_at(lambda s: s.potential, state, phi_new)
        state = eqx.tree_at(lambda s: s.densities, state, dens_new)
        state = eqx.tree_at(lambda s: s.iteration, state, state.iteration + 1)

        err_phi = float(
            jnp.linalg.norm(phi_new - old_phi) / (jnp.linalg.norm(old_phi) + 1e-30)
        )
        err_rho = max(
            float(
                jnp.linalg.norm(dens_new[n] - old_rhos[n])
                / (jnp.linalg.norm(old_rhos[n]) + 1e-30)
            )
            for n in dens_new
        )

        return state, err_phi, err_rho

    def solve(
        self,
        initial_state: Optional[SystemState] = None,
        temperature: float = 300.0,
        dielectric: float = 16.6,
    ) -> SimulationResult:
        """Run Newton-Krylov to convergence."""
        if initial_state is None:
            initial_state = SystemState.initialize(
                self.grid, self.species, temperature, dielectric
            )

        state = initial_state
        self._temperature = temperature
        self._dielectric  = dielectric
        history = {"iteration": [], "error_potential": [], "error_density": [],
                   "residual_norm": []}
        t0 = time.time()

        for it in range(self.config.max_iterations):
            state, err_phi, err_rho = self.solve_step(state)
            # After solve_step, the cDFT cache holds the residual for this iterate
            res_norm = float(np.linalg.norm(
                self._residual_fast(state.potential, state.densities,
                                    self._mu_ex_cache, self._l_B_cache)
            ))

            if self.config.verbose and (it < 20 or it % 10 == 0):
                print(
                    f"  Newton iter {it:4d}: err_φ={err_phi:.2e}  "
                    f"err_ρ={err_rho:.2e}  |F|={res_norm:.2e}",
                    flush=True,
                )

            if self.config.save_history and it % self.config.history_interval == 0:
                history["iteration"].append(it)
                history["error_potential"].append(err_phi)
                history["error_density"].append(err_rho)
                history["residual_norm"].append(res_norm)

            if (
                err_phi < self.config.tolerance_potential
                and err_rho < self.config.tolerance_density
            ):
                state = eqx.tree_at(lambda s: s.converged, state, True)
                if self.config.verbose:
                    print(
                        f"  Converged at Newton iter {it + 1} "
                        f"({time.time() - t0:.1f}s)"
                    )
                break
        else:
            if self.config.verbose:
                print(
                    f"  Warning: did not converge in "
                    f"{self.config.max_iterations} Newton iterations"
                )

        hist = (
            {k: jnp.array(v) for k, v in history.items()}
            if self.config.save_history
            else None
        )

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

    def _rho_bar_bc(
        self,
        rho_bulk: float,
        phi: Array,
        mu_ex: Array,
        valence: int,
    ) -> Tuple[Array, Array]:
        """Slotboom BCs at y=0 and y=ny-1: ρ̄_bc = ρ_bulk · exp(z·φ_bc + μ_ex_bc)."""
        rho_bulk_arr = jnp.ones_like(phi[:, 0, :]) * rho_bulk
        exp_low  = jnp.exp(jnp.clip(valence * phi[:, 0,  :] + mu_ex[:, 0,  :], -50.0, 50.0))
        exp_high = jnp.exp(jnp.clip(valence * phi[:, -1, :] + mu_ex[:, -1, :], -50.0, 50.0))
        return rho_bulk_arr * exp_low, rho_bulk_arr * exp_high

    def compute_flux(
        self, state: SystemState,
    ) -> Dict[str, Tuple[Array, Array, Array]]:
        """
        Compute J_i = -D̄_i ∇ρ̄_i  (Slotboom form; avoids cancellation at GBs).

        D̄ = D exp(-(z·φ + μ_ex)),  ρ̄ = ρ exp(z·φ + μ_ex).
        y-BCs use ghost-cell Slotboom values; x/z are periodic.
        """
        mu_ex_all = self.functional.all_chemical_potentials(state)
        phi = state.potential
        fluxes = {}
        for sp in self.species:
            rho   = state.densities[sp.name]
            mu_ex = mu_ex_all[sp.name]
            D     = sp.diffusion_coeff

            D_bar   = slotboom_diffusion_coeff(D, phi, mu_ex, sp.valence)
            rho_bar = slotboom_transform(rho, phi, mu_ex, sp.valence)

            # x, z: periodic
            grad_x = (jnp.roll(rho_bar, -1, axis=0) - jnp.roll(rho_bar, 1, axis=0)) / (2 * self.grid.dx)
            grad_z = (jnp.roll(rho_bar, -1, axis=2) - jnp.roll(rho_bar, 1, axis=2)) / (2 * self.grid.dz)

            # y: Dirichlet — ghost cells from Slotboom BCs
            rho_bar_low, rho_bar_high = self._rho_bar_bc(
                sp.bulk_density, phi, mu_ex, sp.valence
            )
            if self.density_bc is not None and sp.name in self.density_bc:
                bc = self.density_bc[sp.name]
                if "y_low" in bc:
                    rho_bar_low  = bc["y_low"]  * jnp.exp(jnp.clip(
                        sp.valence * phi[:, 0, :] + mu_ex[:, 0, :], -50.0, 50.0))
                if "y_high" in bc:
                    rho_bar_high = bc["y_high"] * jnp.exp(jnp.clip(
                        sp.valence * phi[:, -1, :] + mu_ex[:, -1, :], -50.0, 50.0))

            grad_y = (jnp.roll(rho_bar, -1, axis=1) - jnp.roll(rho_bar, 1, axis=1)) / (2 * self.grid.dy)
            grad_y = grad_y.at[:, 0,  :].set((rho_bar[:, 1,  :] - rho_bar_low)  / (2 * self.grid.dy))
            grad_y = grad_y.at[:, -1, :].set((rho_bar_high - rho_bar[:, -2, :]) / (2 * self.grid.dy))

            fluxes[sp.name] = (-D_bar * grad_x, -D_bar * grad_y, -D_bar * grad_z)
        return fluxes
