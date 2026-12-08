"""
Electrostatic correlations using Mean Spherical Approximation (MSA).

Provides beyond mean-field corrections to Coulomb interactions.
"""

from typing import Dict, Optional, Tuple
import jax
import jax.numpy as jnp
import equinox as eqx
from jaxtyping import Array, Float

from ionax.core.state import Grid, Species, SystemState
from ionax.core.constants import (
    ELEMENTARY_CHARGE,
    VACUUM_PERMITTIVITY,
    BOLTZMANN_CONSTANT,
    KB_EV,
    bjerrum_length,
)


class MeanSphericalApproximation(eqx.Module):
    """
    Mean Spherical Approximation for electrostatic correlations.

    Computes the second-order direct correlation function C^(2),el
    and the corresponding chemical potential contributions.

    Correlation kernels are cached after first computation to avoid
    rebuilding FFTs on every call (JIT-friendly).
    """
    grid: Grid
    _kernel_cache: dict = eqx.field(static=True, default_factory=dict)

    def __init__(self, grid: Grid):
        self.grid = grid
        self._kernel_cache = {}
    
    def compute_msa_parameter_B(
        self,
        bulk_sum_rho_q2: float,
        mean_diameter: float,
        temperature: float,
        dielectric: float,
    ) -> float:
        """
        Compute MSA screening parameter B (returns a concrete Python float).

        B = (ξ + 1 - √(1 + 2ξ)) / ξ

        where ξ² = κ²σ² and κ is the inverse Debye length.

        ``bulk_sum_rho_q2`` must be Σ ρ_i q_i² WITHOUT the ½ ionic-strength
        factor (Meng 2014 Eqs. 2.25–2.30 convention).

        Uses Python math (not jnp) so the result is always a concrete float
        that can be used as a Python dict key in _get_or_build_kernel.
        """
        import math

        # Bjerrum length in nm (concrete float)
        l_B = float(bjerrum_length(temperature, dielectric))

        # κ² = 4π l_B Σ ρ_i q_i² (nm⁻²)
        kappa_sq = 4.0 * math.pi * l_B * float(bulk_sum_rho_q2)

        # ξ² = κ²σ²
        xi_sq = kappa_sq * float(mean_diameter) ** 2
        xi = math.sqrt(max(xi_sq, 0.0))

        # Avoid division by zero
        xi_safe = max(xi, 1e-10)
        B = (xi_safe + 1.0 - math.sqrt(1.0 + 2.0 * xi_safe)) / xi_safe

        return B
    
    def direct_correlation_function(
        self,
        r: Float[Array, "..."],
        qi: int,
        qj: int,
        sigma: float,
        B: float,
        temperature: float,
        dielectric: float,
    ) -> Float[Array, "..."]:
        """
        Compute MSA second-order direct correlation function C^(2),el.
        
        C^(2),el(r) = -q_i q_j e² / (k_B T ε) * [2B/σ - (B/σ)² r - 1/r]  for r ≤ σ
                    = 0                                                   for r > σ
        """
        kT = BOLTZMANN_CONSTANT * temperature
        
        # Prefactor: e²/(k_B T ε) in appropriate units
        # Use Bjerrum length: l_B = e²/(4π ε₀ ε k_B T)
        l_B = bjerrum_length(temperature, dielectric)
        prefactor = -qi * qj * 4 * jnp.pi * l_B
        
        # Avoid division by zero at r=0
        r_safe = jnp.where(r < 1e-10, 1e-10, r)
        
        # Correlation function
        C2 = prefactor * (2 * B / sigma - (B / sigma)**2 * r - 1.0 / r_safe)
        
        # Zero for r > σ
        C2 = jnp.where(r <= sigma, C2, 0.0)
        
        return C2
    
    def build_correlation_kernel_fft(
        self,
        qi: int,
        qj: int,
        sigma: float,
        B: float,
        temperature: float,
        dielectric: float,
    ) -> Float[Array, "nx ny nz"]:
        r"""
        Analytic Fourier transform of the MSA correlation kernel.

        The real-space kernel (Eq. in ``direct_correlation_function``) is

            C(r) = P·[2B/σ - (B/σ)² r - 1/r]   for 0 ≤ r ≤ σ,  0 otherwise,
            P    = -q_i q_j 4π l_B.

        Because it is spherically symmetric with compact support r ≤ σ, its 3D
        transform is the radial sine transform

            Ĉ(k) = (4π/k) ∫₀^σ C(r) r sin(kr) dr,   Ĉ(0) = 4π ∫₀^σ C(r) r² dr.

        With A = 2B/σ, D = (B/σ)² and the elementary integrals

            I₁ = ∫₀^σ r sin(kr) dr = sin(kσ)/k² - σ cos(kσ)/k
            I₂ = ∫₀^σ r² sin(kr) dr = -σ²cos(kσ)/k + 2σ sin(kσ)/k² + 2cos(kσ)/k³ - 2/k³
            I₃ = ∫₀^σ sin(kr) dr = (1 - cos(kσ))/k

        the integrand r·C(r) = P·[A r - D r² - 1] gives  ∫ = P·(A I₁ - D I₂ - I₃),
        so Ĉ(k) = P·(4π/k)·(A I₁ - D I₂ - I₃), and the k→0 limit is

            Ĉ(0) = P·4π σ² (2B/3 - B²/4 - 1/2).

        This replaces the previous point-sampled real-space kernel, whose −1/r
        term produced a ~1/dx³ spike at the origin cell (r_safe = 1e-10 → 1e10),
        catastrophically corrupting the transform on any resolved grid.  The
        analytic form matches the discrete convolution convention used by
        ``chemical_potential``: Ĉ(k) already approximates the *continuous* FT, so
        μ(r) = ifftn(fftn(ρ)·Ĉ(k)) is the continuum convolution (no dV factor,
        as the old ``· volume_element`` was folding the continuum FT into the
        discrete one).
        """
        prefactor = -qi * qj * 4.0 * jnp.pi * float(bjerrum_length(temperature, dielectric))

        nx, ny, nz = self.grid.shape
        kx = 2.0 * jnp.pi * jnp.fft.fftfreq(nx, d=self.grid.lx / nx)
        ky = 2.0 * jnp.pi * jnp.fft.fftfreq(ny, d=self.grid.ly / ny)
        kz = 2.0 * jnp.pi * jnp.fft.fftfreq(nz, d=self.grid.lz / nz)
        KX, KY, KZ = jnp.meshgrid(kx, ky, kz, indexing="ij")
        k = jnp.sqrt(KX * KX + KY * KY + KZ * KZ)
        safe_k = jnp.where(k > 0.0, k, 1.0)

        A = 2.0 * B / sigma
        D = (B / sigma) ** 2
        ks = safe_k * sigma
        sin_ks = jnp.sin(ks)
        cos_ks = jnp.cos(ks)

        I1 = sin_ks / safe_k**2 - sigma * cos_ks / safe_k
        I2 = (
            -sigma**2 * cos_ks / safe_k
            + 2.0 * sigma * sin_ks / safe_k**2
            + 2.0 * cos_ks / safe_k**3
            - 2.0 / safe_k**3
        )
        I3 = (1.0 - cos_ks) / safe_k

        kernel_nonzero = prefactor * (4.0 * jnp.pi / safe_k) * (A * I1 - D * I2 - I3)

        # Small-kσ series (avoids 1/k³ catastrophic cancellation for very large
        # cells): Ĉ(k) = 4π∫C(r)r²[sin(kr)/kr]dr = Ĉ(0) − (4πk²/6)·M₄ + …,
        # with moments M₂ₙ = ∫₀^σ C(r) r^{2n} dr.  Two terms suffice below kσ≈1e-3.
        M2 = prefactor * sigma**2 * (2.0 * B / 3.0 - B**2 / 4.0 - 0.5)   # = Ĉ(0)/4π
        M4 = prefactor * sigma**4 * (2.0 * B / 5.0 - B**2 / 6.0 - 0.25)
        kernel_series = 4.0 * jnp.pi * (M2 - (safe_k**2 / 6.0) * M4)

        kernel = jnp.where(ks < 1e-3, kernel_series, kernel_nonzero)
        return jnp.where(k > 0.0, kernel, 4.0 * jnp.pi * M2)
    
    def _get_or_build_kernel(
        self, qi, qj, sigma_ij, B, temperature, dielectric,
    ) -> Float[Array, "nx ny nz"]:
        """Get cached kernel or build and cache it."""
        key = (qi, qj, round(sigma_ij, 10), round(float(B), 10),
               round(temperature, 6), round(dielectric, 6))
        if key not in self._kernel_cache:
            self._kernel_cache[key] = self.build_correlation_kernel_fft(
                qi, qj, sigma_ij, B, temperature, dielectric
            )
        return self._kernel_cache[key]

    def chemical_potential(
        self,
        state: SystemState,
        species_name: str,
    ) -> Float[Array, "nx ny nz"]:
        """
        Compute electrostatic correlation chemical potential.

        μ^el_i = μ^el_i[bulk] - k_B T Σ_j ∫ C^(2),el_ij (ρ_j - ρ_j^bulk) dr'

        Correlation kernels are cached for JIT efficiency.
        """
        sp_i = state.get_species(species_name)

        # Debye κ² prefactor needs Σ ρ_i q_i² (NO ½ — that is the ionic-strength
        # convention; using it here made κ low by √2, cf. Meng 2014 Eqs. 2.25-2.30)
        bulk_sum_rho_q2 = sum(
            sp.valence**2 * sp.bulk_density
            for sp in state.species
        )

        # Mean diameter
        mean_sigma = sum(sp.diameter for sp in state.species) / len(state.species)

        # MSA parameter
        B = self.compute_msa_parameter_B(
            bulk_sum_rho_q2, mean_sigma, state.temperature, state.dielectric
        )

        mu_el = jnp.zeros(state.grid.shape)

        for sp_j in state.species:
            sigma_ij = (sp_i.diameter + sp_j.diameter) / 2

            # Get cached kernel
            C2_fft = self._get_or_build_kernel(
                sp_i.valence, sp_j.valence, sigma_ij, B,
                state.temperature, state.dielectric
            )

            # Density fluctuation → convolution
            delta_rho_j = state.densities[sp_j.name] - sp_j.bulk_density
            delta_rho_fft = jnp.fft.fftn(delta_rho_j)
            contrib = jnp.real(jnp.fft.ifftn(delta_rho_fft * C2_fft))
            mu_el = mu_el - contrib

        return mu_el


class CoulombInteractions(eqx.Module):
    """
    Long-range Coulomb interaction free energy and chemical potential.
    """
    grid: Grid
    _poisson_kernel_fft: Float[Array, "nx ny nz"]
    
    def __init__(self, grid: Grid):
        self.grid = grid
        
        # Build FFT of 1/r kernel for Poisson solver
        # In Fourier space: F[1/r] = 4π/k²
        kx, ky, kz = grid.k_vectors
        KX, KY, KZ = jnp.meshgrid(kx, ky, kz, indexing='ij')
        k_sq = KX**2 + KY**2 + KZ**2
        
        # Avoid division by zero at k=0
        k_sq_safe = jnp.where(k_sq == 0, 1.0, k_sq)
        kernel = jnp.where(k_sq == 0, 0.0, 4 * jnp.pi / k_sq_safe)
        
        self._poisson_kernel_fft = kernel
    
    def solve_poisson(
        self,
        charge_density: Float[Array, "nx ny nz"],
        dielectric: float,
    ) -> Float[Array, "nx ny nz"]:
        """
        Solve Poisson equation: -∇·(ε∇φ) = 4π ρ
        
        Using FFT: φ_k = 4π ρ_k / (ε k²)
        """
        rho_fft = jnp.fft.fftn(charge_density)
        phi_fft = rho_fft * self._poisson_kernel_fft / dielectric
        return jnp.real(jnp.fft.ifftn(phi_fft))
    
    def chemical_potential(
        self,
        state: SystemState,
        species_name: str,
    ) -> Float[Array, "nx ny nz"]:
        """
        Coulomb chemical potential: μ^C_i = q_i e φ
        
        where φ is the mean-field electrostatic potential.
        """
        sp = state.get_species(species_name)
        
        # Total charge density (e × Σ q_i ρ_i)
        total_charge = state.total_charge_density
        
        # Solve Poisson equation
        l_B = bjerrum_length(state.temperature, state.dielectric)
        phi = self.solve_poisson(total_charge, 1.0)  # Scaled potential
        
        # Chemical potential (in k_B T units)
        mu_C = sp.valence * l_B * phi
        
        return mu_C


class ShortRangeInteractions(eqx.Module):
    """
    Short-range attractive interactions via square-well potential.

    Used to model quantum mechanical barriers for ion hopping.
    Includes both mobile-mobile and mobile-lattice interactions.
    Mobile-lattice interactions use stationary site densities stored in
    ``lattice_densities``: {site_name: density_array, sigma: diameter}.
    """
    grid: Grid
    well_depths: Dict[Tuple[str, str], float]  # (species_i, species_j) -> ε_ij
    gamma: float = 1.2  # Square-well width parameter
    # Pre-computed densities for stationary lattice sites (fixed, not mobile).
    # Each entry: name -> {"density": Array[nx,ny,nz], "sigma": float (nm),
    #                       "rho_fft": Array (pre-computed FFT of density)}
    lattice_densities: Optional[Dict[str, dict]]
    # Prefactor on the mobile–lattice term in μ_sh. Meng 2014 Eq. (2.24) prints
    # μ_sh = (1/2) Σ_β ∫ ρ_β Φ — i.e. 0.5 also for the Li–site cross term, half
    # the true functional derivative of their Eq. (2.23). Matching the paper's
    # Fig 4 magnitudes requires 0.5 (verified: F_sh(200 K) = −2.43e−4 eV vs
    # paper −2.0e−4 with 0.5, vs −9.2e−4 with 1.0). Set to 1.0 for the strict
    # variational convention μ = δF/δρ.
    lattice_mu_factor: float = 0.5

    _potential_kernel_cache: dict = eqx.field(static=True, default_factory=dict)

    def __init__(
        self,
        grid: Grid,
        well_depths: Dict[Tuple[str, str], float],
        gamma: float = 1.2,
        lattice_densities: Optional[Dict[str, dict]] = None,
        lattice_mu_factor: float = 0.5,
    ):
        self.grid = grid
        self.well_depths = well_depths
        self.gamma = gamma
        self.lattice_mu_factor = lattice_mu_factor
        self._potential_kernel_cache = {}
        # Pre-compute FFT of each lattice density (fixed throughout the run).
        if lattice_densities is not None:
            self.lattice_densities = {
                name: {**info, "rho_fft": jnp.fft.fftn(info["density"])}
                for name, info in lattice_densities.items()
            }
        else:
            self.lattice_densities = None
    
    def square_well_potential(
        self,
        r: Float[Array, "..."],
        sigma_ij: float,
        epsilon_ij: float,
    ) -> Float[Array, "..."]:
        """
        Square-well potential:
        
        Φ(r) = ∞     for r < σ
             = -ε    for σ ≤ r ≤ γσ
             = 0     for r > γσ
        
        Returns finite values for computational purposes.
        """
        # Inner region (hard core) - handled by FMT
        # Attractive region
        attractive = jnp.where(
            (r >= sigma_ij) & (r <= self.gamma * sigma_ij),
            -epsilon_ij,
            0.0
        )
        
        return attractive
    
    def build_potential_kernel_fft(
        self,
        sigma_ij: float,
        epsilon_ij: float,
    ) -> Float[Array, "nx ny nz"]:
        """
        Analytic Fourier transform of the 3D spherically-symmetric square-well.

        For Φ(r) = −ε  on  σ ≤ r ≤ γσ,
            Φ̃(k) = −ε · (4π/k³) · [sin(kγσ) − kγσ cos(kγσ)
                                     − sin(kσ)  + kσ cos(kσ)]
        with k→0 limit  Φ̃(0) = −ε · (4π/3) · (γ³ − 1) σ³.

        This avoids the sub-grid sampling error of the previous
        point-evaluated real-space kernel (which silently zeroes out the
        attractive shell whenever the grid spacing exceeds the well width
        (γ−1)σ — e.g. 0.026 nm shell vs 0.612 nm y-spacing in Meng 2014).
        Matches the discrete convention used by `chemical_potential`:
            μ(r) = ifftn(fft(ρ) · Φ̃(k))   (no volume_element factor).
        """
        nx, ny, nz = self.grid.shape
        dx = self.grid.lx / nx
        dy = self.grid.ly / ny
        dz = self.grid.lz / nz

        kx = 2.0 * jnp.pi * jnp.fft.fftfreq(nx, d=dx)
        ky = 2.0 * jnp.pi * jnp.fft.fftfreq(ny, d=dy)
        kz = 2.0 * jnp.pi * jnp.fft.fftfreq(nz, d=dz)
        KX, KY, KZ = jnp.meshgrid(kx, ky, kz, indexing="ij")
        k2 = KX * KX + KY * KY + KZ * KZ
        k = jnp.sqrt(k2)

        gamma_sigma = self.gamma * sigma_ij
        safe_k = jnp.where(k > 0.0, k, 1.0)
        phi_k_nonzero = (
            -epsilon_ij
            * (4.0 * jnp.pi / (safe_k**3))
            * (
                jnp.sin(safe_k * gamma_sigma)
                - safe_k * gamma_sigma * jnp.cos(safe_k * gamma_sigma)
                - jnp.sin(safe_k * sigma_ij)
                + safe_k * sigma_ij * jnp.cos(safe_k * sigma_ij)
            )
        )
        phi_k_zero = (
            -epsilon_ij * (4.0 * jnp.pi / 3.0) * (gamma_sigma**3 - sigma_ij**3)
        )
        return jnp.where(k > 0.0, phi_k_nonzero, phi_k_zero)
    
    def _get_or_build_potential_kernel(
        self, sigma_ij: float, epsilon_ij: float,
    ) -> Float[Array, "nx ny nz"]:
        """Get cached potential kernel or build and cache it."""
        key = (round(sigma_ij, 10), round(epsilon_ij, 10))
        if key not in self._potential_kernel_cache:
            self._potential_kernel_cache[key] = self.build_potential_kernel_fft(
                sigma_ij, epsilon_ij
            )
        return self._potential_kernel_cache[key]

    def chemical_potential_parts(
        self,
        state: SystemState,
        species_name: str,
    ) -> Tuple[Float[Array, "nx ny nz"], Float[Array, "nx ny nz"]]:
        """
        Return (μ_mm, μ_lat_raw), both in dimensionless kT units:

          μ_mm      = (1/2) Σ_{β mobile} ∫ ρ_β(r') Φ_αβ(|r-r'|) dr'
          μ_lat_raw =       Σ_{s lattice} ∫ ρ_s(r') Φ_αs(|r-r'|) dr'   (factor 1)

        The mobile-mobile 1/2 avoids double-counting. μ_lat_raw carries NO
        prefactor; ``chemical_potential`` applies ``lattice_mu_factor`` to it,
        while the free energy F_sh (Meng 2014 Eq. 2.23) always uses factor 1
        for the mobile–lattice cross term (see TotalExcessFreeEnergy).

        Potential kernels are cached for JIT efficiency.
        """
        sp_i = state.get_species(species_name)
        mu_sh = jnp.zeros(state.grid.shape)

        # ── mobile-mobile interactions ───────────────────────────────────────
        for sp_j in state.species:
            key = (sp_i.name, sp_j.name)
            alt_key = (sp_j.name, sp_i.name)

            if key in self.well_depths:
                epsilon_ij = self.well_depths[key]
            elif alt_key in self.well_depths:
                epsilon_ij = self.well_depths[alt_key]
            else:
                continue  # No interaction defined

            sigma_ij = (sp_i.diameter + sp_j.diameter) / 2
            phi_fft = self._get_or_build_potential_kernel(sigma_ij, epsilon_ij)
            rho_fft = jnp.fft.fftn(state.densities[sp_j.name])
            contrib = jnp.real(jnp.fft.ifftn(rho_fft * phi_fft))
            mu_sh = mu_sh + 0.5 * contrib

        # ── mobile-lattice interactions (factor 1 — raw) ─────────────────────
        mu_lat = jnp.zeros(state.grid.shape)
        if self.lattice_densities is not None:
            for site_name, site_info in self.lattice_densities.items():
                key = (sp_i.name, site_name)
                alt_key = (site_name, sp_i.name)

                if key in self.well_depths:
                    epsilon_ij = self.well_depths[key]
                elif alt_key in self.well_depths:
                    epsilon_ij = self.well_depths[alt_key]
                else:
                    continue  # No interaction defined

                sigma_site = site_info["sigma"]
                sigma_ij = (sp_i.diameter + sigma_site) / 2
                phi_fft = self._get_or_build_potential_kernel(sigma_ij, epsilon_ij)
                rho_fft = site_info["rho_fft"]
                contrib = jnp.real(jnp.fft.ifftn(rho_fft * phi_fft))
                mu_lat = mu_lat + contrib

        # well_depths are in eV; convert to dimensionless kT units
        kT_eV = KB_EV * state.temperature
        return mu_sh / kT_eV, mu_lat / kT_eV

    def chemical_potential(
        self,
        state: SystemState,
        species_name: str,
    ) -> Float[Array, "nx ny nz"]:
        """
        Short-range chemical potential entering the Euler–Lagrange equation:

        μ^sh_α = (1/2) Σ_{β mobile} ∫ ρ_β Φ_αβ dr'
               + lattice_mu_factor · Σ_{s lattice} ∫ ρ_s Φ_αs dr'

        With lattice_mu_factor=0.5 this matches Meng 2014 Eq. (2.24) (the
        paper's printed convention, validated against its Fig 4); with 1.0 it
        is the strict functional derivative of Eq. (2.23).
        """
        mu_mm, mu_lat = self.chemical_potential_parts(state, species_name)
        return mu_mm + self.lattice_mu_factor * mu_lat
