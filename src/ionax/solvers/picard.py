"""
Picard and Newton-Krylov equilibrium solvers for fully periodic cells (no electrodes).

Iterates the grand-canonical Euler-Lagrange fixed point directly:

    ρ_i(r) = ρ_i^bulk · exp[ −z_i φ(r) − Δμ_i^ex(r) − V_i^ext(r) ]   (kT units)

with φ from the periodic FFT Poisson solve and Δμ_i^ex = μ_i^ex(r) − μ_i^ex,bulk
(the bulk offset is evaluated once on a uniform state, so a homogeneous system
is an exact fixed point).  There is no Nernst-Planck transport step and no
Dirichlet plane anywhere — this is the right solver for periodic crystal /
amorphous cells with an MLIP-derived external landscape (e.g. argyrodite
Li7PS6, glassy Li2S-P2S5), where the Gummel solver's y-boundary bulk pinning
would imprint an artificial plane on the structured density.

Charge neutrality: the FFT Poisson kernel zeroes the k=0 mode, which is
exactly the uniform neutralizing background (jellium).  A structured fixed
anion charge can still be passed via ``fixed_charge``.

Canonical option: ``fix_total_number=True`` rescales each density after the
exponential update so ∫ρ_i dV stays at ρ_i^bulk·V — the Lagrange-multiplier
adjustment for a closed cell with a fixed Li count.
"""

import time
from typing import Dict, Optional, Tuple

import numpy as np
import jax.numpy as jnp
import equinox as eqx
from jaxtyping import Array, Float

from ionax.core.state import Grid, Species, SystemState, SimulationResult
from ionax.core.constants import bjerrum_length
from ionax.cdft.fmt import FMTVariant
from ionax.cdft.functional import TotalExcessFreeEnergy
from ionax.numerics.convolution import (
    build_poisson_kernel,
    solve_poisson_fft,
    gradient_central,
)


class PicardEquilibriumSolver:
    """
    Damped Picard (optionally Anderson-accelerated) iteration of the
    equilibrium Euler-Lagrange equation on a fully periodic cell.

    Parameters:
        grid, species: As for the other solvers.
        config: SolverConfig (max_iterations, tolerances, anderson_depth...).
        fmt_variant, well_depths, lattice_densities: Forwarded to
            TotalExcessFreeEnergy.
        fixed_charge: Static charge density (e·nm⁻³) added to the Poisson
            right-hand side (e.g. a structured anion lattice).  The uniform
            part is irrelevant (k=0 dropped).
        external_potentials: {species_name: V_ext(r) in kT units}, e.g. from
            ``ionax.landscape.adapter.to_external_potential``.
        ideal: If True, skip the excess functional entirely (μ_ex = 0) —
            pure Boltzmann statistics in V_ext + mean-field φ.  With neutral
            species this reproduces ρ ∝ exp(−V_ext) exactly (pipeline
            validation mode).
        fix_total_number: Rescale each ρ_i to conserve ∫ρ_i dV (canonical
            cell with a fixed ion count).  Default True.
        mixing: Linear mixing parameter α for ρ ← (1−α)ρ_old + αρ_new.
        max_exponent: Clip on the Boltzmann exponent (kT units).
    """

    def __init__(
        self,
        grid: Grid,
        species: Tuple[Species, ...],
        config=None,
        fmt_variant: FMTVariant = FMTVariant.WHITE_BEAR,
        well_depths: Optional[Dict[Tuple[str, str], float]] = None,
        lattice_densities: Optional[Dict] = None,
        fixed_charge: Optional[Float[Array, "nx ny nz"]] = None,
        external_potentials: Optional[Dict[str, Float[Array, "nx ny nz"]]] = None,
        ideal: bool = False,
        fix_total_number: bool = True,
        mixing: float = 0.1,
        max_exponent: float = 50.0,
        include_msa: bool = True,
    ):
        from ionax.solvers.base import SolverConfig

        self.grid = grid
        self.species = species
        self.config = config or SolverConfig()
        self.ideal = ideal
        self.fix_total_number = fix_total_number
        self.mixing = mixing
        self.max_exponent = max_exponent

        self.functional = None
        if not ideal:
            self.functional = TotalExcessFreeEnergy(
                species, grid, fmt_variant=fmt_variant,
                well_depths=well_depths, lattice_densities=lattice_densities,
                include_msa=include_msa,
            )

        self.poisson_kernel = build_poisson_kernel(
            grid.nx, grid.ny, grid.nz, grid.lx, grid.ly, grid.lz
        )
        self.fixed_charge = (
            fixed_charge if fixed_charge is not None else jnp.zeros(grid.shape)
        )
        self.external_potentials = external_potentials

        # Bulk μ_ex offsets (computed lazily at first solve, needs T/ε).
        self._bulk_mu_ex: Optional[Dict[str, float]] = None

    # ── Bulk reference ───────────────────────────────────────────────────────

    def _bulk_offsets(self, temperature: float, dielectric: float) -> Dict[str, float]:
        """μ_i^ex of the uniform bulk mixture (scalar per species).

        Evaluated by running the functional on a uniform state; any point of
        the resulting field is the bulk value (uniform in, uniform out).
        """
        if self.ideal:
            return {sp.name: 0.0 for sp in self.species}
        if self._bulk_mu_ex is None:
            uniform = SystemState.initialize(
                self.grid, self.species, temperature, dielectric
            )
            offsets = {}
            for sp in self.species:
                mu = self.functional.chemical_potential(uniform, sp.name)
                offsets[sp.name] = float(mu.reshape(-1)[0])
            self._bulk_mu_ex = offsets
        return self._bulk_mu_ex

    # ── One Picard update ────────────────────────────────────────────────────

    def _picard_map(self, state: SystemState) -> SystemState:
        """φ ← Poisson[ρ];  ρ_i ← ρ_i^bulk exp(−z_iφ − Δμ_i^ex − V_i^ext)."""
        bulk_mu = self._bulk_offsets(state.temperature, state.dielectric)

        # Poisson (periodic FFT; k=0 dropped ⇒ implicit jellium background)
        charge = self.fixed_charge
        for sp in self.species:
            charge = charge + sp.valence * state.densities[sp.name]
        l_B = bjerrum_length(state.temperature, state.dielectric)
        phi = solve_poisson_fft(4.0 * jnp.pi * l_B * charge, self.poisson_kernel)
        state = eqx.tree_at(lambda s: s.potential, state, phi)

        new_densities = {}
        for sp in self.species:
            exponent = sp.valence * phi
            if not self.ideal:
                mu_ex = self.functional.chemical_potential(state, sp.name)
                exponent = exponent + mu_ex - bulk_mu[sp.name]
            if self.external_potentials is not None and sp.name in self.external_potentials:
                exponent = exponent + self.external_potentials[sp.name]
            exponent = jnp.clip(exponent, -self.max_exponent, self.max_exponent)
            rho_new = sp.bulk_density * jnp.exp(-exponent)

            if self.fix_total_number:
                n_target = sp.bulk_density * self.grid.n_points
                rho_new = rho_new * (n_target / jnp.sum(rho_new))

            new_densities[sp.name] = jnp.maximum(rho_new, 1e-30)

        return eqx.tree_at(lambda s: s.densities, state, new_densities)

    # ── Solver interface ─────────────────────────────────────────────────────

    def solve_step(self, state: SystemState) -> Tuple[SystemState, float, float]:
        """One damped Picard iteration. Returns (new_state, err_phi, err_rho)."""
        old_phi = state.potential
        old_rhos = {n: r for n, r in state.densities.items()}

        mapped = self._picard_map(state)

        mixed = {
            n: (1.0 - self.mixing) * old_rhos[n] + self.mixing * mapped.densities[n]
            for n in mapped.densities
        }
        state = eqx.tree_at(lambda s: s.densities, mapped, mixed)
        state = eqx.tree_at(lambda s: s.iteration, state, state.iteration + 1)

        err_phi = float(
            jnp.linalg.norm(state.potential - old_phi)
            / (jnp.linalg.norm(old_phi) + 1e-30)
        )
        err_rho = max(
            float(
                jnp.linalg.norm(mixed[n] - old_rhos[n])
                / (jnp.linalg.norm(old_rhos[n]) + 1e-30)
            )
            for n in mixed
        )
        return state, err_phi, err_rho

    def solve(
        self,
        initial_state: Optional[SystemState] = None,
        temperature: float = 300.0,
        dielectric: float = 16.6,
    ) -> SimulationResult:
        """Run damped Picard (with optional Anderson mixing) to convergence."""
        if initial_state is None:
            initial_state = SystemState.initialize(
                self.grid, self.species, temperature, dielectric
            )

        state = initial_state
        history = {"iteration": [], "error_potential": [], "error_density": []}
        t0 = time.time()

        depth = self.config.anderson_depth
        x_hist, gx_hist = [], []

        for it in range(self.config.max_iterations):
            if depth >= 2:
                # Anderson on the density vector (potential is a pure
                # function of ρ, so mixing ρ alone is sufficient).
                x_k = self._pack(state)
                mapped = self._picard_map(state)
                gx_k = self._pack(mapped)
                x_hist.append(x_k)
                gx_hist.append(gx_k)
                if len(x_hist) > depth:
                    x_hist.pop(0)
                    gx_hist.pop(0)
                x_new = self._anderson_mix(x_hist, gx_hist)
                new_state = self._unpack(x_new, mapped)
                err_phi = float(
                    jnp.linalg.norm(new_state.potential - state.potential)
                    / (jnp.linalg.norm(state.potential) + 1e-30)
                )
                err_rho = max(
                    float(
                        jnp.linalg.norm(
                            new_state.densities[sp.name] - state.densities[sp.name]
                        )
                        / (jnp.linalg.norm(state.densities[sp.name]) + 1e-30)
                    )
                    for sp in self.species
                )
                state = eqx.tree_at(lambda s: s.iteration, new_state, it + 1)
            else:
                state, err_phi, err_rho = self.solve_step(state)

            if self.config.verbose and (it < 10 or it % 25 == 0):
                rho0 = state.densities[self.species[0].name]
                print(
                    f"  iter {it:4d}: err_ρ={err_rho:.2e}  "
                    f"ρ=[{float(rho0.min()):.3e}, {float(rho0.max()):.3e}]",
                    flush=True,
                )

            if self.config.save_history and it % self.config.history_interval == 0:
                history["iteration"].append(it)
                history["error_potential"].append(err_phi)
                history["error_density"].append(err_rho)

            if err_rho < self.config.tolerance_density:
                state = eqx.tree_at(lambda s: s.converged, state, True)
                if self.config.verbose:
                    print(f"  Converged at iter {it + 1} ({time.time() - t0:.1f}s)")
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
        return SimulationResult(final_state=state, history=hist, conductivity=None)

    # ── Anderson helpers (density vector only) ───────────────────────────────

    def _pack(self, state: SystemState) -> np.ndarray:
        return np.concatenate(
            [np.asarray(state.densities[sp.name]).ravel() for sp in self.species]
        )

    def _unpack(self, x: np.ndarray, template: SystemState) -> SystemState:
        n = self.grid.n_points
        densities = {}
        offset = 0
        for sp in self.species:
            rho = jnp.maximum(
                jnp.array(x[offset:offset + n]).reshape(self.grid.shape), 1e-30
            )
            if self.fix_total_number:
                n_target = sp.bulk_density * self.grid.n_points
                rho = rho * (n_target / jnp.sum(rho))
            densities[sp.name] = rho
            offset += n
        return eqx.tree_at(lambda s: s.densities, template, densities)

    def _anderson_mix(self, x_hist: list, gx_hist: list) -> np.ndarray:
        """Type-I Anderson: constrained least-squares over residual history."""
        m = len(x_hist)
        beta = self.config.anderson_damping
        F = np.column_stack([gx_hist[i] - x_hist[i] for i in range(m)])
        if m == 1:
            return x_hist[0] + beta * F[:, 0]
        A = np.zeros((m + 1, m + 1))
        A[:m, :m] = F.T @ F + 1e-10 * np.eye(m)
        A[:m, m] = 1.0
        A[m, :m] = 1.0
        b = np.zeros(m + 1)
        b[m] = 1.0
        try:
            alpha = np.linalg.solve(A, b)[:m]
        except np.linalg.LinAlgError:
            alpha = np.ones(m) / m
        x_new = np.zeros_like(x_hist[0])
        for i in range(m):
            x_new += alpha[i] * ((1.0 - beta) * x_hist[i] + beta * gx_hist[i])
        return x_new

    # ── Log-space mixing (experimental) ─────────────────────────────────────

    def _log_mix(self, rho_old: dict, rho_new: dict) -> dict:
        """Mix in log-density space: ρ = exp((1-α)·ln ρ_old + α·ln ρ_new)."""
        return {
            n: jnp.exp(
                (1.0 - self.mixing) * jnp.log(jnp.maximum(rho_old[n], 1e-30))
                + self.mixing * jnp.log(jnp.maximum(rho_new[n], 1e-30))
            )
            for n in rho_old
        }

    # ── Diagnostics ──────────────────────────────────────────────────────────

    def compute_flux(self, state: SystemState) -> Dict[str, Tuple[Array, Array, Array]]:
        """Equilibrium flux (should vanish at convergence — residual check)."""
        fluxes = {}
        for sp in self.species:
            rho = state.densities[sp.name]
            mu = sp.valence * state.potential
            if not self.ideal:
                mu = mu + self.functional.chemical_potential(state, sp.name)
            if self.external_potentials is not None and sp.name in self.external_potentials:
                mu = mu + self.external_potentials[sp.name]
            grad_rho = gradient_central(rho, self.grid.dx, self.grid.dy, self.grid.dz)
            grad_mu = gradient_central(mu, self.grid.dx, self.grid.dy, self.grid.dz)
            D = sp.diffusion_coeff
            fluxes[sp.name] = tuple(
                -D * (grad_rho[i] + rho * grad_mu[i]) for i in range(3)
            )
        return fluxes


# ── Newton-Krylov solver for the periodic E-L equation ───────────────────────

class PeriodicNKSolver:
    """
    Log-domain Newton-Krylov solver for the periodic equilibrium E-L equation.

    Solves the fixed-point condition in log-density space:

        F_i(r) = ln(ρ_i/ρ̄_i) + z_iφ[ρ](r) + Δμ_ex_i[ρ](r) + V_ext_i(r) = 0

    where Δμ_ex_i = μ_ex_i[ρ] − μ_ex_i^bulk and φ is the periodic FFT solution
    with k=0 dropped (jellium background).

    Working in log space keeps ρ strictly positive without clipping and avoids
    the exponential blowup that destabilises Picard at η→1 sites.  Newton's
    method provides quadratic convergence once we are in the basin.

    The Jacobian-vector product uses a frozen-μ_ex approximation (same cache
    trick as ``NewtonKrylovSolver``): μ_ex is recomputed once per outer Newton
    step (expensive FMT FFTs), then GMRES uses that cached value for all inner
    Krylov iterations.  Only the electrostatic response (cheap FFT Poisson) is
    exact in the JVP.  This gives quadratic convergence in practice with ~50×
    fewer FMT evaluations than a full Jacobian.

    Parameters mirror ``PicardEquilibriumSolver``; extra NK controls:
        gmres_maxiter, gmres_tol, gmres_restart: GMRES parameters.
        backtrack_alpha: Armijo sufficient-decrease constant.
        max_backtrack: Maximum halving steps in line search.
        fd_epsilon: Finite-difference step for JVP.
    """

    def __init__(
        self,
        grid: Grid,
        species: Tuple[Species, ...],
        config=None,
        fmt_variant: FMTVariant = FMTVariant.WHITE_BEAR,
        well_depths=None,
        lattice_densities=None,
        fixed_charge=None,
        external_potentials=None,
        ideal: bool = False,
        fix_total_number: bool = True,
        gmres_maxiter: int = 50,
        gmres_tol: float = 1e-4,
        gmres_restart: int = 30,
        backtrack_alpha: float = 1e-4,
        max_backtrack: int = 30,
        fd_epsilon: float = 1e-6,
        include_msa: bool = True,
    ):
        from ionax.solvers.base import SolverConfig

        self.grid = grid
        self.species = species
        self.config = config or SolverConfig()
        self.ideal = ideal
        self.fix_total_number = fix_total_number
        self.gmres_maxiter = gmres_maxiter
        self.gmres_tol = gmres_tol
        self.gmres_restart = gmres_restart
        self.backtrack_alpha = backtrack_alpha
        self.max_backtrack = max_backtrack
        self.fd_epsilon = fd_epsilon

        self.functional = None
        if not ideal:
            self.functional = TotalExcessFreeEnergy(
                species, grid, fmt_variant=fmt_variant,
                well_depths=well_depths, lattice_densities=lattice_densities,
                include_msa=include_msa,
            )

        self.poisson_kernel = build_poisson_kernel(
            grid.nx, grid.ny, grid.nz, grid.lx, grid.ly, grid.lz
        )
        self.fixed_charge = (
            fixed_charge if fixed_charge is not None else jnp.zeros(grid.shape)
        )
        self.external_potentials = external_potentials

        # Per-Newton-step caches
        self._bulk_mu_ex: Optional[Dict[str, float]] = None
        self._cached_mu_ex: Optional[Dict[str, Array]] = None
        self._cached_l_B: float = 0.0

    # ── Pack / unpack in log-density space ───────────────────────────────────

    def _pack(self, densities: Dict[str, Array]) -> np.ndarray:
        """Stack ln(ρ_i/ρ̄_i) for all species into a flat NumPy vector."""
        parts = []
        for sp in self.species:
            rho = jnp.maximum(densities[sp.name], 1e-30)
            parts.append(np.asarray(jnp.log(rho / sp.bulk_density).ravel()))
        return np.concatenate(parts)

    def _unpack(self, u: np.ndarray) -> Dict[str, Array]:
        """Unpack log-density vector → density dict (with number conservation)."""
        n = self.grid.n_points
        densities = {}
        offset = 0
        for sp in self.species:
            u_i = jnp.array(u[offset:offset + n]).reshape(self.grid.shape)
            rho = sp.bulk_density * jnp.exp(jnp.clip(u_i, -60.0, 60.0))
            if self.fix_total_number:
                n_target = sp.bulk_density * self.grid.n_points
                rho = rho * (n_target / jnp.sum(rho))
            densities[sp.name] = jnp.maximum(rho, 1e-30)
            offset += n
        return densities

    # ── Bulk reference (cached after first call) ─────────────────────────────

    def _bulk_offsets(self, temperature: float, dielectric: float) -> Dict[str, float]:
        if self.ideal:
            return {sp.name: 0.0 for sp in self.species}
        if self._bulk_mu_ex is None:
            uniform = SystemState.initialize(
                self.grid, self.species, temperature, dielectric
            )
            offsets = {}
            for sp in self.species:
                mu = self.functional.chemical_potential(uniform, sp.name)
                offsets[sp.name] = float(mu.reshape(-1)[0])
            self._bulk_mu_ex = offsets
        return self._bulk_mu_ex

    # ── Poisson solve ─────────────────────────────────────────────────────────

    def _phi(self, densities: Dict[str, Array]) -> Array:
        charge = self.fixed_charge
        for sp in self.species:
            charge = charge + sp.valence * densities[sp.name]
        return solve_poisson_fft(
            4.0 * jnp.pi * self._cached_l_B * charge, self.poisson_kernel
        )

    # ── Residual ─────────────────────────────────────────────────────────────

    def _residual_full(self, u: np.ndarray, temperature: float,
                       dielectric: float) -> np.ndarray:
        """Full residual — recomputes FMT μ_ex and updates the cache."""
        densities = self._unpack(u)
        state = SystemState.initialize(
            self.grid, self.species, temperature, dielectric,
            initial_densities=densities,
        )
        self._cached_l_B = bjerrum_length(temperature, dielectric)
        phi = self._phi(densities)
        state = eqx.tree_at(lambda s: s.potential, state, phi)

        bulk_mu = self._bulk_offsets(temperature, dielectric)
        parts = []
        new_cache = {}
        for sp in self.species:
            rho = densities[sp.name]
            u_i = jnp.log(jnp.maximum(rho / sp.bulk_density, 1e-300))

            if not self.ideal:
                mu_ex = self.functional.chemical_potential(state, sp.name)
                new_cache[sp.name] = mu_ex
                delta_mu = mu_ex - bulk_mu[sp.name]
            else:
                mu_ex = jnp.zeros(self.grid.shape)
                new_cache[sp.name] = mu_ex
                delta_mu = mu_ex

            v_ext = (
                self.external_potentials.get(sp.name, jnp.zeros(self.grid.shape))
                if self.external_potentials else jnp.zeros(self.grid.shape)
            )
            F_i = u_i + sp.valence * phi + delta_mu + v_ext
            # Canonical constraint: subtract spatial mean = self-consistent μ shift
            # that enforces ∫ρ = N.  Without this, GMRES solves the wrong (grand-
            # canonical) Newton direction and stagnates at |F| ≠ 0.
            if self.fix_total_number:
                F_i = F_i - jnp.mean(F_i)
            parts.append(np.asarray(F_i.ravel()))

        self._cached_mu_ex = new_cache
        return np.concatenate(parts)

    def _residual_fast(self, u: np.ndarray) -> np.ndarray:
        """Fast residual — reuses cached μ_ex, only re-solves Poisson (cheap)."""
        densities = self._unpack(u)
        phi = self._phi(densities)

        bulk_mu = self._bulk_mu_ex or {sp.name: 0.0 for sp in self.species}
        parts = []
        for sp in self.species:
            rho = densities[sp.name]
            u_i = jnp.log(jnp.maximum(rho / sp.bulk_density, 1e-300))
            mu_ex = self._cached_mu_ex[sp.name] if self._cached_mu_ex else jnp.zeros(self.grid.shape)
            delta_mu = mu_ex - bulk_mu.get(sp.name, 0.0)
            v_ext = (
                self.external_potentials.get(sp.name, jnp.zeros(self.grid.shape))
                if self.external_potentials else jnp.zeros(self.grid.shape)
            )
            F_i = u_i + sp.valence * phi + delta_mu + v_ext
            if self.fix_total_number:
                F_i = F_i - jnp.mean(F_i)
            parts.append(np.asarray(F_i.ravel()))

        return np.concatenate(parts)

    # ── JVP via finite differences (full residual, cache save/restore) ───────

    def _jvp(self, u: np.ndarray, F_u: np.ndarray, v: np.ndarray,
             temperature: float, dielectric: float) -> np.ndarray:
        """J(u)·v ≈ [F_full(u + ε·v) − F_u] / ε  (true JFNK).

        Uses the full residual (FMT included) for each Krylov vector.  This is
        one FMT evaluation per GMRES iteration — expensive but correct.  The
        μ_ex cache is saved before and restored after so the GMRES inner loop
        does not corrupt the cache for the outer iteration.

        For linear problems or small FMT corrections, the frozen-μ_ex
        approximation (F_fast) would be equivalent and cheaper; use the full
        residual here because the crystalline-regime FMT Hessian has negative
        eigenvalues that make the frozen-J direction non-descending.
        """
        v_norm = np.linalg.norm(v)
        if v_norm < 1e-30:
            return np.zeros_like(v)
        eps = self.fd_epsilon * (1.0 + np.linalg.norm(u)) / v_norm
        saved_cache = (
            {k: v for k, v in self._cached_mu_ex.items()}
            if self._cached_mu_ex is not None else None
        )
        F_pert = self._residual_full(u + eps * v, temperature, dielectric)
        self._cached_mu_ex = saved_cache  # restore cache to point u
        return (F_pert - F_u) / eps

    # ── Armijo line search on FULL residual ──────────────────────────────────

    def _armijo_full(self, u: np.ndarray, dx: np.ndarray,
                     f0_sq: float, temperature: float,
                     dielectric: float) -> Tuple[np.ndarray, float, bool]:
        """Find α by Armijo condition on the full (FMT) residual.

        Returns (u_new, |F(u_new)|, accepted).  Always re-evaluates the full
        residual — expensive (one FMT per backtrack) but correct: the frozen-μ_ex
        fast residual gives a misleading signal when the FMT term changes.
        """
        alpha = 1.0
        for _ in range(self.max_backtrack):
            u_trial = u + alpha * dx
            F_trial = self._residual_full(u_trial, temperature, dielectric)
            f_sq = float(np.dot(F_trial, F_trial))
            if f_sq < (1.0 - 2.0 * self.backtrack_alpha * alpha) * f0_sq:
                return u_trial, float(np.sqrt(f_sq)), True
            alpha *= 0.5
        # Return the last trial even if Armijo was not satisfied.
        return u + alpha * dx, float(np.sqrt(f_sq)), False

    # ── One outer Newton / gradient step ─────────────────────────────────────

    def _newton_step(self, u: np.ndarray, temperature: float,
                     dielectric: float) -> Tuple[np.ndarray, float, float]:
        """One log-space NK step with full-residual Armijo.

        Strategy:
          1. Compute full residual F — updates FMT cache.
          2. GMRES (true JFNK: full-residual JVPs) → Newton direction dx_nk.
          3. Full-residual Armijo on dx_nk.
          4. If GMRES failed or Armijo rejected, fall back to gradient-descent
             direction dx_gd = −F with its own Armijo.
          5. If both fail, take a tiny safety step along −F.

        Returns (u_new, err_rho, |F_new|).
        """
        from ionax.solvers.newton_krylov import _gmres_numpy

        F = self._residual_full(u, temperature, dielectric)
        f0_sq = float(np.dot(F, F))

        # ── 1. GMRES candidate direction ─────────────────────────────────────
        # F_full already sets the cache to u; use it as the base for JVPs
        def matvec(v):
            return self._jvp(u, F, v, temperature, dielectric)

        try:
            dx_nk, gmres_info = _gmres_numpy(
                matvec, -F,
                maxiter=self.gmres_maxiter,
                tol=self.gmres_tol,
                restart=self.gmres_restart,
            )
            gmres_ok = True
        except np.linalg.LinAlgError:
            dx_nk = -F  # singular Hessenberg → fall through to gradient descent
            gmres_ok = False
            gmres_info = -1

        # ── 2. Full-residual Armijo on NK direction ───────────────────────────
        # Trust-region cap: if GMRES returned a huge direction (ill-conditioned J),
        # cap ‖dx_nk‖ to ‖F‖ so the step stays in the linear-approximation regime.
        # Without this, max_backtrack=10 can't reach the small α needed for Armijo.
        if gmres_ok:
            f_norm_cur = np.sqrt(f0_sq)
            dx_norm = np.linalg.norm(dx_nk)
            if self.config.verbose:
                conv = "cvg" if gmres_info == 0 else "no-cvg"
                ratio = dx_norm / max(f_norm_cur, 1e-15)
                capped = "→capped" if dx_norm > f_norm_cur else ""
                print(f"    GMRES:{conv} ‖dx‖/‖F‖={ratio:.2f}{capped}", flush=True)
            if dx_norm > f_norm_cur and f_norm_cur > 1e-15:
                dx_nk = dx_nk * (f_norm_cur / dx_norm)

            u_new, f_new, accepted = self._armijo_full(
                u, dx_nk, f0_sq, temperature, dielectric
            )
        else:
            accepted = False

        # ── 3. Gradient-descent fallback ──────────────────────────────────────
        if not accepted:
            u_new, f_new, accepted = self._armijo_full(
                u, -F, f0_sq, temperature, dielectric
            )

        # ── 4. Canonical Picard safety step if everything failed ─────────────
        # Near a spurious critical point of ‖F‖², both the NK and -F directions
        # fail Armijo because J^T F ≈ 0 there.  The EL Boltzmann fixed-point
        # u_picard = u − F followed by canonical normalization (∫ρ = N) escapes
        # this by mapping to the correct basin without minimising ‖F‖².
        # A tiny mixing (0.05) keeps it conservative; _unpack already normalises.
        if not accepted:
            u_raw = u - F
            rho_picard = self._unpack(u_raw)   # normalises to ∫ρ = N
            u_picard = self._pack(rho_picard)
            u_new = u + 0.05 * (u_picard - u)
            F_safe = self._residual_full(u_new, temperature, dielectric)
            f_new = float(np.linalg.norm(F_safe))

        # ── Density-change error ──────────────────────────────────────────────
        rho_old = self._unpack(u)
        rho_new = self._unpack(u_new)
        err_rho = max(
            float(
                jnp.linalg.norm(rho_new[sp.name] - rho_old[sp.name])
                / (jnp.linalg.norm(rho_old[sp.name]) + 1e-30)
            )
            for sp in self.species
        )
        return u_new, err_rho, f_new

    # ── Public interface ──────────────────────────────────────────────────────

    def solve(
        self,
        initial_state: Optional[SystemState] = None,
        temperature: float = 300.0,
        dielectric: float = 16.6,
    ) -> SimulationResult:
        """Run log-domain Newton-Krylov to convergence."""
        if initial_state is None:
            initial_state = SystemState.initialize(
                self.grid, self.species, temperature, dielectric
            )
        # Ensure bulk cache is warm before first residual
        self._cached_l_B = bjerrum_length(temperature, dielectric)
        self._bulk_offsets(temperature, dielectric)

        densities = initial_state.densities
        u = self._pack(densities)

        history = {"iteration": [], "error_density": [], "residual_norm": []}
        t0 = time.time()
        converged = False

        t_step = time.time()
        for it in range(self.config.max_iterations):
            u, err_rho, f_norm = self._newton_step(u, temperature, dielectric)
            dt = time.time() - t_step
            t_step = time.time()

            if self.config.verbose and (it < 10 or it % 5 == 0):
                rho_i = self._unpack(u)[self.species[0].name]
                print(
                    f"  NK iter {it:4d}: err_ρ={err_rho:.2e}  |F|={f_norm:.2e}  "
                    f"ρ=[{float(rho_i.min()):.3e}, {float(rho_i.max()):.3e}]"
                    f"  ({dt:.1f}s)",
                    flush=True,
                )

            if self.config.save_history and it % self.config.history_interval == 0:
                history["iteration"].append(it)
                history["error_density"].append(err_rho)
                history["residual_norm"].append(f_norm)

            f_tol = self.config.tolerance_residual
            f_tol_ok = (f_tol <= 0.0 or f_norm < f_tol)
            if err_rho < self.config.tolerance_density and f_tol_ok:
                converged = True
                if self.config.verbose:
                    print(f"  Converged at NK iter {it + 1} ({time.time() - t0:.1f}s)")
                break
        else:
            if self.config.verbose:
                print(f"  Warning: did not converge in {self.config.max_iterations} NK iterations")

        final_densities = self._unpack(u)
        phi = self._phi(final_densities)
        state = SystemState.initialize(
            self.grid, self.species, temperature, dielectric,
            initial_densities=final_densities,
        )
        state = eqx.tree_at(lambda s: s.potential, state, phi)
        state = eqx.tree_at(lambda s: s.converged, state, converged)
        state = eqx.tree_at(lambda s: s.iteration, state, it + 1)

        hist = (
            {k: jnp.array(v) for k, v in history.items()}
            if self.config.save_history else None
        )
        return SimulationResult(final_state=state, history=hist, conductivity=None)
