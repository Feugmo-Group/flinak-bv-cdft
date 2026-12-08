"""3D PNP-DDFT solver — Poisson-Nernst-Planck + classical DFT via diffrax.

Solves the coupled system for N ionic species on a periodic 3D box:

    ∂ρ_i/∂t = ∇·( ρ_i ∇μ_i_loc )

    μ_i_loc(r,t) = ln ρ_i(r,t)
                 + μ_i^ex_hs [{ρ}](r,t)      ← FMT hard-sphere (ionax)
                 + μ_i^ex_el [{ρ}](r,t)       ← MSA electrostatic correlations
                 + z_i φ(r,t)                 ← mean-field electrostatic drift
                 − μ_i_bulk                   ← bulk reference (zero at ρ=ρ_bulk)

    −∇²φ = 4π ℓ_B Σ_j z_j ρ_j(r,t)         ← Poisson (FFT, solved each substep)

Spectral flux (jadft _rhs_3d pattern): fluxes computed via FFT gradients on
the periodic box — spectrally accurate, no finite-difference stencil artefacts.

Time integration: diffrax Tsit5 with PID adaptive step control.
Early termination: diffrax SteadyStateEvent when ‖dρ/dt‖ < tol.
"""

from __future__ import annotations

from typing import NamedTuple, Optional, Tuple

import diffrax
import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Array

from ionax.core.constants import bjerrum_length
from ionax.core.state import Grid, Species, SystemState
from ionax.cdft.functional import TotalExcessFreeEnergy
from ionax.numerics.convolution import build_poisson_kernel, solve_poisson_fft

jax.config.update("jax_enable_x64", True)


class PNPDDFTResult(NamedTuple):
    """Output of PNPDDFTSolver3D.solve."""
    rho_final: Array   # (n_species, nx, ny, nz)
    t_final: float
    n_steps: int
    converged: bool


class PNPDDFTSolver3D(eqx.Module):
    """Adaptive 3D PNP-DDFT solver via diffrax.

    Combines:
    - Spectral flux divergence (jadft _rhs_3d pattern, periodic periodic box)
    - FFT Poisson solver (ionax, all-species charge density)
    - TotalExcessFreeEnergy (FMT + MSA + optional short-range, ionax)

    Parameters
    ----------
    functional : TotalExcessFreeEnergy
        cDFT excess free energy.  Built outside and passed in so callers
        can tune FMT variant, MSA, short-range independently.
    grid : Grid
        ionax 3D periodic grid.
    species : tuple of Species
        All ionic species; ordering determines axis-0 of rho_stack.
    temperature : float
        Temperature in Kelvin.
    dielectric : float
        Relative dielectric constant.
    t1 : float
        Maximum dimensionless time to integrate.
    dt0 : float
        Initial step-size guess (PIDController adapts from here).
    rtol, atol : float
        PID adaptive step tolerances.
    steady_rtol, steady_atol : float
        SteadyStateEvent tolerances (early termination at equilibrium).
    max_steps : int
        Hard step-count cap passed to diffeqsolve.
    rho_min : float
        Density floor (prevents log(0)).
    """

    # -- cDFT functional and precomputed arrays --------------------------------
    functional: TotalExcessFreeEnergy
    _template_state: SystemState       # bulk densities; replaced each RHS call
    _poisson_kernel: Array             # (nx, ny, nz) real — 1/k², k=0 → 0
    _Kx: Array                         # (nx, ny, nz) spectral wavevectors
    _Ky: Array
    _Kz: Array
    _mu_bulk: Array                    # (n_species,) — ln ρ_bulk + μ^ex_bulk
    _rho_bulk: Array                   # (n_species,)
    _valences: Array                   # (n_species,) float
    _bjerrum: float
    _species_names: Tuple[str, ...] = eqx.field(static=True)
    _n_species: int = eqx.field(static=True)

    # -- ODE solver parameters -------------------------------------------------
    t1: float
    dt0: float
    rtol: float
    atol: float
    steady_rtol: float
    steady_atol: float
    rho_min: float
    max_steps: int = eqx.field(static=True)

    def __init__(
        self,
        functional: TotalExcessFreeEnergy,
        grid: Grid,
        species: Tuple[Species, ...],
        temperature: float,
        dielectric: float,
        *,
        t1: float = 20.0,
        dt0: float = 1e-3,
        rtol: float = 1e-5,
        atol: float = 1e-7,
        steady_rtol: float = 1e-7,
        steady_atol: float = 1e-9,
        max_steps: int = 100_000,
        rho_min: float = 1e-14,
    ):
        self.functional = functional
        self.t1 = t1
        self.dt0 = dt0
        self.rtol = rtol
        self.atol = atol
        self.steady_rtol = steady_rtol
        self.steady_atol = steady_atol
        self.max_steps = max_steps
        self.rho_min = rho_min
        self._n_species = len(species)
        self._species_names = tuple(sp.name for sp in species)

        # Bjerrum length in nm (same length unit as the grid)
        self._bjerrum = float(bjerrum_length(temperature, dielectric))

        # Spectral wavenumber meshgrids  (precomputed once, shape (nx,ny,nz))
        kx_1d, ky_1d, kz_1d = grid.k_vectors
        Kx, Ky, Kz = jnp.meshgrid(kx_1d, ky_1d, kz_1d, indexing="ij")
        self._Kx = Kx
        self._Ky = Ky
        self._Kz = Kz

        # FFT Poisson kernel: 1/k² with k=0 component set to 0 (mean φ = 0)
        self._poisson_kernel = build_poisson_kernel(
            grid.nx, grid.ny, grid.nz, grid.lx, grid.ly, grid.lz
        )

        # Per-species bulk arrays
        self._rho_bulk = jnp.array([sp.bulk_density for sp in species])
        self._valences = jnp.array([float(sp.valence) for sp in species])

        # Template SystemState at uniform bulk densities (used in tree_at)
        self._template_state = SystemState.initialize(
            grid, species, temperature, dielectric
        )

        # Precompute bulk excess chemical potentials  μ^ex_bulk_i = ⟨μ_i^ex(ρ_bulk)⟩
        # At uniform density all grid points have the same value; take mean for safety.
        mu_bulk_list = []
        for sp in species:
            mu_ex_bulk = functional.chemical_potential(self._template_state, sp.name)
            mu_bulk_i = float(jnp.log(sp.bulk_density) + jnp.mean(mu_ex_bulk))
            mu_bulk_list.append(mu_bulk_i)
        self._mu_bulk = jnp.array(mu_bulk_list)

    # -------------------------------------------------------------------------
    # Internal RHS
    # -------------------------------------------------------------------------

    def _rhs(self, t: float, rho_stack: Array, args) -> Array:
        """∂ρ_i/∂t for all species stacked along axis 0.

        Parameters
        ----------
        rho_stack : Array, shape (n_species, nx, ny, nz)
        """
        rho_safe = jnp.clip(rho_stack, self.rho_min)

        # -- 1. Poisson solve: φ from total free charge density ---------------
        #    −∇²φ = 4π ℓ_B Σ_i z_i ρ_i
        rho_charge = jnp.sum(
            self._valences[:, None, None, None] * rho_safe, axis=0
        )  # (nx, ny, nz)
        phi = solve_poisson_fft(
            4.0 * jnp.pi * self._bjerrum * rho_charge,
            self._poisson_kernel,
        )  # (nx, ny, nz), units kT/e

        # -- 2. Rebuild SystemState with current densities (for cDFT) ----------
        names = self._species_names
        state = eqx.tree_at(
            lambda s: tuple(s.densities[name] for name in names),
            self._template_state,
            tuple(rho_safe[i] for i in range(self._n_species)),
        )

        # -- 3. Per-species spectral flux → ∂ρ_i/∂t ---------------------------
        drho_list = []
        for i, name in enumerate(names):
            rho_i = rho_safe[i]         # (nx, ny, nz)
            z_i = self._valences[i]

            # Local electrochemical potential (zero at equilibrium)
            mu_ex_i = self.functional.chemical_potential(state, name)
            mu_loc_i = (
                jnp.log(rho_i / self._rho_bulk[i])
                + mu_ex_i
                + z_i * phi
                - self._mu_bulk[i]
            )

            # Spectral gradient of μ_loc
            mu_hat = jnp.fft.fftn(mu_loc_i)
            gx = jnp.real(jnp.fft.ifftn(1j * self._Kx * mu_hat))
            gy = jnp.real(jnp.fft.ifftn(1j * self._Ky * mu_hat))
            gz = jnp.real(jnp.fft.ifftn(1j * self._Kz * mu_hat))

            # Flux: J_i = −ρ_i ∇μ_loc_i
            jx_hat = jnp.fft.fftn(-rho_i * gx)
            jy_hat = jnp.fft.fftn(-rho_i * gy)
            jz_hat = jnp.fft.fftn(-rho_i * gz)

            # Continuity: ∂ρ_i/∂t = −∇·J_i  (spectral divergence)
            div_j = jnp.real(jnp.fft.ifftn(
                1j * (self._Kx * jx_hat + self._Ky * jy_hat + self._Kz * jz_hat)
            ))
            drho_list.append(-div_j)

        return jnp.stack(drho_list, axis=0)  # (n_species, nx, ny, nz)

    # -------------------------------------------------------------------------
    # Public API
    # -------------------------------------------------------------------------

    def solve(self, rho_init_stack: Array) -> PNPDDFTResult:
        """Integrate to steady state using Tsit5 + SteadyStateEvent.

        Parameters
        ----------
        rho_init_stack : Array, shape (n_species, nx, ny, nz)
            Initial density field for each species.

        Returns
        -------
        PNPDDFTResult
        """
        # Wrap _rhs in a plain Python closure so diffrax/equinox cannot trace
        # through `self` and find the FMT complex kernel arrays (which would
        # trigger diffrax's "complex dtype" compatibility error).
        _rhs = self._rhs

        def vf(t, y, args):
            return _rhs(t, y, args)

        term = diffrax.ODETerm(vf)
        controller = diffrax.PIDController(rtol=self.rtol, atol=self.atol)
        cond_fn = diffrax.steady_state_event(
            rtol=self.steady_rtol, atol=self.steady_atol
        )
        event = diffrax.Event(cond_fn=cond_fn)

        sol = diffrax.diffeqsolve(
            term,
            diffrax.Tsit5(),
            t0=0.0,
            t1=self.t1,
            dt0=self.dt0,
            y0=rho_init_stack,
            stepsize_controller=controller,
            event=event,
            max_steps=self.max_steps,
            throw=False,
        )

        rho_final = jnp.clip(sol.ys[-1], self.rho_min)
        converged = bool(
            diffrax.is_event(sol.result) | diffrax.is_successful(sol.result)
        )
        return PNPDDFTResult(
            rho_final=rho_final,
            t_final=float(sol.ts[-1]),
            n_steps=int(sol.stats["num_steps"]),
            converged=converged,
        )

    def solve_trajectory(
        self,
        rho_init_stack: Array,
        t_save: Optional[Array] = None,
        n_save: int = 50,
    ) -> Tuple[Array, Array]:
        """Integrate and return (t, trajectory) snapshots.

        Parameters
        ----------
        rho_init_stack : Array, shape (n_species, nx, ny, nz)
        t_save : Array, optional
            Times at which to save.  Defaults to n_save log-spaced points.
        n_save : int
            Number of save points when t_save is not provided.

        Returns
        -------
        t : Array, shape (n_save,)
        trajectory : Array, shape (n_save, n_species, nx, ny, nz)
        """
        if t_save is None:
            t_save = jnp.logspace(-3, jnp.log10(self.t1), n_save)

        _rhs = self._rhs

        def vf(t, y, args):
            return _rhs(t, y, args)

        term = diffrax.ODETerm(vf)
        controller = diffrax.PIDController(rtol=self.rtol, atol=self.atol)

        sol = diffrax.diffeqsolve(
            term,
            diffrax.Tsit5(),
            t0=float(t_save[0]) * 0.1,
            t1=float(t_save[-1]),
            dt0=self.dt0,
            y0=rho_init_stack,
            saveat=diffrax.SaveAt(ts=t_save),
            stepsize_controller=controller,
            max_steps=self.max_steps,
            throw=False,
        )
        return sol.ts, sol.ys

    # -------------------------------------------------------------------------
    # Convenience constructor
    # -------------------------------------------------------------------------

    @classmethod
    def from_system(
        cls,
        grid: Grid,
        species: Tuple[Species, ...],
        temperature: float,
        dielectric: float,
        *,
        well_depths=None,
        **solver_kwargs,
    ) -> "PNPDDFTSolver3D":
        """Build solver with default TotalExcessFreeEnergy (FMT + MSA).

        Parameters
        ----------
        well_depths : dict, optional
            Short-range square-well depths {(name_a, name_b): depth_kT}.
        **solver_kwargs
            Forwarded to __init__ (t1, dt0, rtol, atol, max_steps, rho_min).
        """
        from ionax.cdft.fmt import FMTVariant
        functional = TotalExcessFreeEnergy(
            species, grid,
            fmt_variant=FMTVariant.WHITE_BEAR,
            well_depths=well_depths,
        )
        return cls(functional, grid, species, temperature, dielectric, **solver_kwargs)
