"""
Fundamental Measure Theory (FMT) for hard-sphere free energy.

Implements both Rosenfeld FMT and Modified FMT (White Bear version).
"""

from typing import Tuple, Dict, Callable, Optional
from enum import Enum
from functools import partial

import jax
import jax.numpy as jnp
import equinox as eqx
from jaxtyping import Array, Float

from ionax.core.state import Grid, Species, SystemState
from ionax.numerics.convolution import convolve_fft, spherical_shell_integral_single


class FMTVariant(Enum):
    """FMT functional variants."""
    ROSENFELD = "rosenfeld"
    WHITE_BEAR = "white_bear"
    MFMT = "mfmt"
    ESFMT = "esfmt"   # Lutsko 2020 — Carnahan-Starling EOS + optional Warp GPU


class WeightFunctions(eqx.Module):
    """
    FMT weight functions for a given species.
    
    Weight functions characterize hard-sphere geometry:
    - ω³: Volume (Heaviside)
    - ω²: Surface area (delta on sphere)
    - ω¹: Mean curvature
    - ω⁰: Gaussian curvature
    - ω²_vec: Surface normal vector
    """
    radius: float
    grid: Grid
    
    # Cached FFT of weight functions
    omega3_fft: Float[Array, "nx ny nz"]
    omega2_fft: Float[Array, "nx ny nz"]
    omega1_fft: Float[Array, "nx ny nz"]
    omega0_fft: Float[Array, "nx ny nz"]
    omega2_vec_fft: Tuple[Float[Array, "nx ny nz"], ...]
    
    def __init__(self, radius: float, grid: Grid):
        self.radius = radius
        self.grid = grid
        
        # Generate weight functions in real space and FFT
        self.omega3_fft = self._compute_omega3_fft()
        self.omega2_fft = self._compute_omega2_fft()
        self.omega1_fft = self.omega2_fft / (4 * jnp.pi * radius)
        self.omega0_fft = self.omega2_fft / (4 * jnp.pi * radius**2)
        self.omega2_vec_fft = self._compute_omega2_vec_fft()
    
    def _compute_omega3_fft(self) -> Float[Array, "nx ny nz"]:
        """FFT of Heaviside weight function (volume of sphere)."""
        R = self.radius
        kx, ky, kz = self.grid.k_vectors
        KX, KY, KZ = jnp.meshgrid(kx, ky, kz, indexing='ij')
        k = jnp.sqrt(KX**2 + KY**2 + KZ**2)
        
        # Analytical Fourier transform of θ(R - |r|)
        # F[θ(R-r)] = 4π(sin(kR) - kR*cos(kR)) / k³
        # Handle k=0 separately
        k_safe = jnp.where(k == 0, 1.0, k)
        kR = k_safe * R
        
        omega3_k = jnp.where(
            k == 0,
            4 * jnp.pi * R**3 / 3,
            4 * jnp.pi * (jnp.sin(kR) - kR * jnp.cos(kR)) / k_safe**3
        )
        return omega3_k
    
    def _compute_omega2_fft(self) -> Float[Array, "nx ny nz"]:
        """FFT of delta weight function (surface area)."""
        R = self.radius
        kx, ky, kz = self.grid.k_vectors
        KX, KY, KZ = jnp.meshgrid(kx, ky, kz, indexing='ij')
        k = jnp.sqrt(KX**2 + KY**2 + KZ**2)
        
        # F[δ(|r|-R)] = 4πR² sinc(kR) where sinc(x) = sin(x)/x
        k_safe = jnp.where(k == 0, 1.0, k)
        kR = k_safe * R
        
        omega2_k = jnp.where(
            k == 0,
            4 * jnp.pi * R**2,
            4 * jnp.pi * R**2 * jnp.sin(kR) / kR
        )
        return omega2_k
    
    def _compute_omega2_vec_fft(self) -> Tuple[Float[Array, "nx ny nz"], ...]:
        """FFT of vector weight function (surface normal)."""
        R = self.radius
        kx, ky, kz = self.grid.k_vectors
        KX, KY, KZ = jnp.meshgrid(kx, ky, kz, indexing='ij')
        k = jnp.sqrt(KX**2 + KY**2 + KZ**2)
        
        # F[r/|r| δ(|r|-R)] = -i k̂ * derivative term
        k_safe = jnp.where(k == 0, 1.0, k)
        kR = k_safe * R
        
        # Common factor: -i * 4πR * (sin(kR)/kR - cos(kR)) / k
        common = jnp.where(
            k == 0,
            0.0,
            -1j * 4 * jnp.pi * R * (jnp.sin(kR) / kR - jnp.cos(kR)) / k_safe
        )
        
        omega2_x = common * KX / k_safe
        omega2_y = common * KY / k_safe
        omega2_z = common * KZ / k_safe
        
        # Set k=0 to zero (no contribution from uniform component)
        omega2_x = jnp.where(k == 0, 0.0, omega2_x)
        omega2_y = jnp.where(k == 0, 0.0, omega2_y)
        omega2_z = jnp.where(k == 0, 0.0, omega2_z)
        
        return (omega2_x, omega2_y, omega2_z)


class FundamentalMeasureTheory(eqx.Module):
    """
    Fundamental Measure Theory module for hard-sphere excess free energy.

    Supports ROSENFELD, WHITE_BEAR, MFMT, and ESFMT variants.
    ESFMT (Lutsko 2020) uses A=1, B=−1 → Carnahan-Starling EOS and accepts
    an optional ``use_warp=True`` flag for GPU dispatch via NVIDIA Warp.
    """
    variant: FMTVariant = eqx.field(static=True)
    use_warp: bool = eqx.field(static=True)
    weight_functions: Dict[str, WeightFunctions]
    # Pre-computed weighted-density contribution from static lattice sites
    # (Meng 2014 §2.3.1: weighted densities n_α sum over all hard-sphere
    # species, mobile + stationary). None when no lattice is configured.
    lattice_n_alpha: Optional[Dict[str, Float[Array, "nx ny nz"]]]

    def __init__(
        self,
        species: Tuple[Species, ...],
        grid: Grid,
        variant: FMTVariant = FMTVariant.WHITE_BEAR,
        use_warp: bool = False,
        lattice_sigma: Optional[Dict[str, float]] = None,
        lattice_densities: Optional[Dict[str, Float[Array, "nx ny nz"]]] = None,
    ):
        self.variant = variant
        self.use_warp = use_warp
        wf = {sp.name: WeightFunctions(sp.radius, grid) for sp in species}

        if lattice_sigma is not None and lattice_densities is not None:
            shape = grid.shape
            n0 = jnp.zeros(shape); n1 = jnp.zeros(shape)
            n2 = jnp.zeros(shape); n3 = jnp.zeros(shape)
            n1vx = jnp.zeros(shape); n1vy = jnp.zeros(shape); n1vz = jnp.zeros(shape)
            n2vx = jnp.zeros(shape); n2vy = jnp.zeros(shape); n2vz = jnp.zeros(shape)
            for name, sigma in lattice_sigma.items():
                R = sigma / 2.0
                lwf = WeightFunctions(R, grid)
                wf[name] = lwf
                rho_fft = jnp.fft.fftn(lattice_densities[name])
                n3 = n3 + jnp.real(jnp.fft.ifftn(rho_fft * lwf.omega3_fft))
                n2 = n2 + jnp.real(jnp.fft.ifftn(rho_fft * lwf.omega2_fft))
                n1 = n1 + jnp.real(jnp.fft.ifftn(rho_fft * lwf.omega1_fft))
                n0 = n0 + jnp.real(jnp.fft.ifftn(rho_fft * lwf.omega0_fft))
                vx = jnp.real(jnp.fft.ifftn(rho_fft * lwf.omega2_vec_fft[0]))
                vy = jnp.real(jnp.fft.ifftn(rho_fft * lwf.omega2_vec_fft[1]))
                vz = jnp.real(jnp.fft.ifftn(rho_fft * lwf.omega2_vec_fft[2]))
                n2vx = n2vx + vx; n2vy = n2vy + vy; n2vz = n2vz + vz
                scale = 1.0 / (4.0 * jnp.pi * R)
                n1vx = n1vx + vx * scale
                n1vy = n1vy + vy * scale
                n1vz = n1vz + vz * scale
            self.lattice_n_alpha = {
                "n0": n0, "n1": n1, "n2": n2, "n3": n3,
                "n2_vec": (n2vx, n2vy, n2vz),
                "n1_vec": (n1vx, n1vy, n1vz),
            }
        else:
            self.lattice_n_alpha = None

        self.weight_functions = wf
    
    def compute_weighted_densities(
        self,
        densities: Dict[str, Float[Array, "nx ny nz"]],
        species: Tuple[Species, ...],
    ) -> Dict[str, Float[Array, "nx ny nz"]]:
        """
        Compute all weighted densities n_α from species densities.
        
        n_α(r) = Σ_i ∫ ρ_i(r') ω_i^(α)(r - r') dr'
        """
        grid = list(self.weight_functions.values())[0].grid
        shape = grid.shape
        
        n0 = jnp.zeros(shape)
        n1 = jnp.zeros(shape)
        n2 = jnp.zeros(shape)
        n3 = jnp.zeros(shape)
        n1_vec_x = jnp.zeros(shape)
        n1_vec_y = jnp.zeros(shape)
        n1_vec_z = jnp.zeros(shape)
        n2_vec_x = jnp.zeros(shape)
        n2_vec_y = jnp.zeros(shape)
        n2_vec_z = jnp.zeros(shape)
        
        for sp in species:
            wf = self.weight_functions[sp.name]
            rho = densities[sp.name]
            rho_fft = jnp.fft.fftn(rho)
            
            # Scalar weighted densities (convolution via FFT)
            n3 = n3 + jnp.real(jnp.fft.ifftn(rho_fft * wf.omega3_fft))
            n2 = n2 + jnp.real(jnp.fft.ifftn(rho_fft * wf.omega2_fft))
            n1 = n1 + jnp.real(jnp.fft.ifftn(rho_fft * wf.omega1_fft))
            n0 = n0 + jnp.real(jnp.fft.ifftn(rho_fft * wf.omega0_fft))
            
            # Vector weighted densities
            R = sp.radius
            n2_vec_x = n2_vec_x + jnp.real(jnp.fft.ifftn(rho_fft * wf.omega2_vec_fft[0]))
            n2_vec_y = n2_vec_y + jnp.real(jnp.fft.ifftn(rho_fft * wf.omega2_vec_fft[1]))
            n2_vec_z = n2_vec_z + jnp.real(jnp.fft.ifftn(rho_fft * wf.omega2_vec_fft[2]))
            
            n1_vec_x = n1_vec_x + jnp.real(jnp.fft.ifftn(rho_fft * wf.omega2_vec_fft[0])) / (4 * jnp.pi * R)
            n1_vec_y = n1_vec_y + jnp.real(jnp.fft.ifftn(rho_fft * wf.omega2_vec_fft[1])) / (4 * jnp.pi * R)
            n1_vec_z = n1_vec_z + jnp.real(jnp.fft.ifftn(rho_fft * wf.omega2_vec_fft[2])) / (4 * jnp.pi * R)
        
        if self.lattice_n_alpha is not None:
            n0 = n0 + self.lattice_n_alpha["n0"]
            n1 = n1 + self.lattice_n_alpha["n1"]
            n2 = n2 + self.lattice_n_alpha["n2"]
            n3 = n3 + self.lattice_n_alpha["n3"]
            lvx2, lvy2, lvz2 = self.lattice_n_alpha["n2_vec"]
            lvx1, lvy1, lvz1 = self.lattice_n_alpha["n1_vec"]
            n2_vec_x = n2_vec_x + lvx2
            n2_vec_y = n2_vec_y + lvy2
            n2_vec_z = n2_vec_z + lvz2
            n1_vec_x = n1_vec_x + lvx1
            n1_vec_y = n1_vec_y + lvy1
            n1_vec_z = n1_vec_z + lvz1

        return {
            "n0": n0, "n1": n1, "n2": n2, "n3": n3,
            "n1_vec": (n1_vec_x, n1_vec_y, n1_vec_z),
            "n2_vec": (n2_vec_x, n2_vec_y, n2_vec_z),
        }
    
    def free_energy_density(
        self,
        weighted_densities: Dict[str, Float[Array, "nx ny nz"]],
    ) -> Float[Array, "nx ny nz"]:
        """
        Compute FMT free energy density Φ_hs(r).
        """
        n0 = weighted_densities["n0"]
        n1 = weighted_densities["n1"]
        n2 = weighted_densities["n2"]
        n3 = weighted_densities["n3"]
        n1_vec = weighted_densities["n1_vec"]
        n2_vec = weighted_densities["n2_vec"]
        
        # Dot products
        n1_dot_n2 = n1_vec[0] * n2_vec[0] + n1_vec[1] * n2_vec[1] + n1_vec[2] * n2_vec[2]
        n2_dot_n2 = n2_vec[0]**2 + n2_vec[1]**2 + n2_vec[2]**2
        
        # Regularize to avoid division by zero
        eta = jnp.clip(n3, 0.0, 0.999)
        one_minus_eta = 1.0 - eta
        
        if self.variant == FMTVariant.MFMT:
            # MFMT free energy density — Lian 2016 Eq. 6 (same structure as White Bear,
            # but ξ functions replace ∂Φ/∂n_α in the chemical potential path).
            # Here we compute Φ directly from the ξ definitions for consistency.
            log_term = jnp.log(one_minus_eta)
            eta_safe = jnp.where(eta < 1e-10, 1e-10, eta)

            # Scalar dispersion integral coefficient f(η) = ln(1-η)/n3 + 1/(1-η)²
            # appearing in ξ_2 and ξ_V2
            f_coeff = jnp.where(
                eta < 1e-10,
                -1.0,  # lim_{η→0} [ln(1-η)/η] = -1
                log_term / eta_safe + 1.0 / one_minus_eta**2
            )

            phi = (
                -n0 * log_term
                + n1 * n2 / one_minus_eta
                + f_coeff * (n2**2 - n2_dot_n2) / (12.0 * jnp.pi)
                - n1_dot_n2 / one_minus_eta
            )
            phi = jnp.where(eta < 1e-10, 0.0, phi)
            return phi

        if self.variant == FMTVariant.ESFMT:
            # esFMT — Lutsko 2020 (A=1, B=−1 → Carnahan-Starling EOS).
            # Tensor fields for planar/1D geometry: T = nv2⊗nv2 (rank-1 tensor)
            #   nvTnv = nv2·T·nv2 = |nv2|⁴,  Tr(T²) = |nv2|⁴,  Tr(T³) = |nv2|⁶
            from ionax.cdft.esfmt import esFMTFunctional, WeightedDensities as WD
            nv2_sq = n2_dot_n2
            wd = WD(
                n0=n0, n1=n1, n2=n2, eta=n3,
                nv1_dot_nv2=n1_dot_n2,
                nv2_sq=nv2_sq,
                nvTnv=nv2_sq**2,
                T2=nv2_sq**2,
                T3=nv2_sq**3,
            )
            return esFMTFunctional(A=1.0, B=-1.0, use_warp=self.use_warp).free_energy_density(wd)

        if self.variant == FMTVariant.ROSENFELD:
            phi = (
                -n0 * jnp.log(one_minus_eta)
                + n1 * n2 / one_minus_eta
                + (n2**3 - 3 * n2 * n2_dot_n2) / (24 * jnp.pi * one_minus_eta**2)
                - n1_dot_n2 / one_minus_eta
            )
        else:  # WHITE_BEAR
            # White Bear version with improved dimensional crossover
            log_term = jnp.log(one_minus_eta)
            eta_safe = jnp.where(eta == 0, 1e-10, eta)
            
            phi3_coeff = (
                log_term / (36 * jnp.pi * eta_safe**2)
                + 1.0 / (36 * jnp.pi * eta_safe * one_minus_eta**2)
            )
            
            phi_vec_coeff = (
                log_term / (12 * jnp.pi * eta_safe**2)
                + 1.0 / (12 * jnp.pi * eta_safe * one_minus_eta**2)
            )
            
            phi = (
                -n0 * jnp.log(one_minus_eta)
                + n1 * n2 / one_minus_eta
                + phi3_coeff * n2**3
                - n1_dot_n2 / one_minus_eta
                - phi_vec_coeff * n2 * n2_dot_n2
            )
            
            # Handle η → 0 limit
            phi = jnp.where(eta < 1e-10, 0.0, phi)
        
        return phi
    
    def compute_derivatives(
        self,
        weighted_densities: Dict[str, Float[Array, "nx ny nz"]],
    ) -> Dict[str, Float[Array, "nx ny nz"]]:
        """
        Compute partial derivatives ∂Φ/∂n_α for chemical potential calculation.
        """
        n0 = weighted_densities["n0"]
        n1 = weighted_densities["n1"]
        n2 = weighted_densities["n2"]
        n3 = weighted_densities["n3"]
        n1_vec = weighted_densities["n1_vec"]
        n2_vec = weighted_densities["n2_vec"]
        
        n1_dot_n2 = n1_vec[0] * n2_vec[0] + n1_vec[1] * n2_vec[1] + n1_vec[2] * n2_vec[2]
        n2_dot_n2 = n2_vec[0]**2 + n2_vec[1]**2 + n2_vec[2]**2
        
        eta = jnp.clip(n3, 0.0, 0.999)
        one_minus_eta = 1.0 - eta
        
        if self.variant == FMTVariant.MFMT:
            # MFMT ξ functions — Lian 2016 Eqs 7-12.
            # These replace ∂Φ/∂n_α; chemical_potential() convolves them with ω_i.
            log_term = jnp.log(one_minus_eta)
            eta_safe = jnp.where(eta < 1e-10, 1e-10, eta)

            # f(η) = ln(1-η)/η + 1/(1-η)²   [appears in ξ_2, ξ_V2]
            f_coeff = jnp.where(
                eta < 1e-10, -1.0, log_term / eta_safe + 1.0 / one_minus_eta**2
            )

            # g(η) = ln(1-η)/(18πη²) + (1-3η+(1-η)²)/(36πη²(1-η)³)
            # Simplified: (1-3η+(1-η)²) = 1-3η+1-2η+η² = 2-5η+η² — keep symbolic
            numerator_g = 1.0 - 3.0 * eta_safe + one_minus_eta**2
            g_coeff = jnp.where(
                eta < 1e-10,
                0.0,
                log_term / (18.0 * jnp.pi * eta_safe**2)
                + numerator_g / (36.0 * jnp.pi * eta_safe**2 * one_minus_eta**3)
            )

            # ξ_0 = -ln(1 - n₃)
            dphi_dn0 = -log_term

            # ξ_1 = n₂ / (1 - n₃)
            dphi_dn1 = n2 / one_minus_eta

            # ξ_2 = n₁/(1-n₃) + f(η)·(n₂² - n_V2²)/(12πn₃)
            dphi_dn2 = (
                n1 / one_minus_eta
                + f_coeff * (n2**2 - n2_dot_n2) / (12.0 * jnp.pi * eta_safe)
            )

            # ξ_3 = n₀/(1-n₃) + (n₁n₂ - n_V1·n_V2)/(1-n₃)²
            #       - g(η)·(n₂³ - 3n₂n_V2²)
            dphi_dn3 = (
                n0 / one_minus_eta
                + (n1 * n2 - n1_dot_n2) / one_minus_eta**2
                - g_coeff * (n2**3 - 3.0 * n2 * n2_dot_n2)
            )

            # ξ_V1 = -n_V2 / (1 - n₃)
            dphi_dn1_vec = tuple(-n2_vec[i] / one_minus_eta for i in range(3))

            # ξ_V2 = -n_V1/(1-n₃) + f(η)·n₂·n_V2/(6πn₃)
            dphi_dn2_vec = tuple(
                -n1_vec[i] / one_minus_eta
                + f_coeff * n2 * n2_vec[i] / (6.0 * jnp.pi * eta_safe)
                for i in range(3)
            )

            # η → 0 limits
            dphi_dn0 = jnp.where(eta < 1e-10, 0.0, dphi_dn0)
            dphi_dn1 = jnp.where(eta < 1e-10, 0.0, dphi_dn1)
            dphi_dn2 = jnp.where(eta < 1e-10, 0.0, dphi_dn2)
            dphi_dn3 = jnp.where(eta < 1e-10, 0.0, dphi_dn3)

            return {
                "dphi_dn0": dphi_dn0,
                "dphi_dn1": dphi_dn1,
                "dphi_dn2": dphi_dn2,
                "dphi_dn3": dphi_dn3,
                "dphi_dn1_vec": dphi_dn1_vec,
                "dphi_dn2_vec": dphi_dn2_vec,
            }

        if self.variant == FMTVariant.ESFMT:
            # Derivatives via JAX autodiff through esFMTFunctional (always JAX path
            # for derivatives — the Warp kernel is used in free_energy_density only).
            # Tensor fields: planar/1D geometry  nvTnv = T2 = |nv2|⁴, T3 = |nv2|⁶
            from ionax.cdft.esfmt import esFMTFunctional, WeightedDensities as WD
            nv2_sq = n2_dot_n2

            def _phi_sum(n0_, n1_, n2_, eta_, nv1n2_, nv2sq_):
                wd_ = WD(
                    n0=n0_, n1=n1_, n2=n2_, eta=eta_,
                    nv1_dot_nv2=nv1n2_, nv2_sq=nv2sq_,
                    nvTnv=nv2sq_**2, T2=nv2sq_**2, T3=nv2sq_**3,
                )
                return esFMTFunctional(A=1.0, B=-1.0, use_warp=False).free_energy_density(wd_).sum()

            grads = jax.grad(_phi_sum, argnums=(0, 1, 2, 3, 4, 5))(
                n0, n1, n2, n3, n1_dot_n2, nv2_sq
            )
            dphi_dn0, dphi_dn1, dphi_dn2, dphi_dn3 = grads[:4]
            dphi_d_nv1n2, dphi_d_nv2sq = grads[4], grads[5]

            # Chain rule: nv1·nv2 and |nv2|² back to vector components
            # d(nv1·nv2)/d(nv1_i) = nv2_i;  d(|nv2|²)/d(nv2_i) = 2 nv2_i
            dphi_dn1_vec = tuple(dphi_d_nv1n2 * n2_vec[i] for i in range(3))
            dphi_dn2_vec = tuple(
                dphi_d_nv1n2 * n1_vec[i] + dphi_d_nv2sq * 2.0 * n2_vec[i]
                for i in range(3)
            )

            return {
                "dphi_dn0": dphi_dn0,
                "dphi_dn1": dphi_dn1,
                "dphi_dn2": dphi_dn2,
                "dphi_dn3": dphi_dn3,
                "dphi_dn1_vec": dphi_dn1_vec,
                "dphi_dn2_vec": dphi_dn2_vec,
            }

        if self.variant == FMTVariant.ROSENFELD:
            dphi_dn0 = -jnp.log(one_minus_eta)
            dphi_dn1 = n2 / one_minus_eta
            dphi_dn2 = (
                n1 / one_minus_eta
                + (n2**2 - n2_dot_n2) / (8 * jnp.pi * one_minus_eta**2)
            )
            dphi_dn3 = (
                n0 / one_minus_eta
                + (n1 * n2 - n1_dot_n2) / one_minus_eta**2
                + (n2**3 - 3 * n2 * n2_dot_n2) / (12 * jnp.pi * one_minus_eta**3)
            )
            
            dphi_dn1_vec = tuple(-n2_vec[i] / one_minus_eta for i in range(3))
            dphi_dn2_vec = tuple(
                -n1_vec[i] / one_minus_eta - n2 * n2_vec[i] / (4 * jnp.pi * one_minus_eta**2)
                for i in range(3)
            )
        else:  # WHITE_BEAR
            log_term = jnp.log(one_minus_eta)
            eta_safe = jnp.where(eta < 1e-10, 1e-10, eta)

            dphi_dn0 = -log_term

            dphi_dn1 = n2 / one_minus_eta

            phi3_coeff = (
                log_term / (36 * jnp.pi * eta_safe**2)
                + 1.0 / (36 * jnp.pi * eta_safe * one_minus_eta**2)
            )
            phi_vec_coeff = (
                log_term / (12 * jnp.pi * eta_safe**2)
                + 1.0 / (12 * jnp.pi * eta_safe * one_minus_eta**2)
            )

            dphi_dn2 = (
                n1 / one_minus_eta
                + 3.0 * phi3_coeff * n2**2
                - phi_vec_coeff * n2_dot_n2
            )

            # Full dΦ/dn3 for White Bear (previously incomplete).
            # dφ3_coeff/dη = -1/((1-η) 36π η²) - 2 ln(1-η)/(36π η³)
            #               + [-1/(36π η²(1-η)²) + 2/(36π η(1-η)³)]
            # dφ_vec_coeff/dη = same pattern with factor 3
            dphi3_coeff_deta = (
                -1.0 / (one_minus_eta * 36 * jnp.pi * eta_safe**2)
                - 2.0 * log_term / (36 * jnp.pi * eta_safe**3)
                - 1.0 / (36 * jnp.pi * eta_safe**2 * one_minus_eta**2)
                + 2.0 / (36 * jnp.pi * eta_safe * one_minus_eta**3)
            )
            dphivec_coeff_deta = (
                -1.0 / (one_minus_eta * 12 * jnp.pi * eta_safe**2)
                - 2.0 * log_term / (12 * jnp.pi * eta_safe**3)
                - 1.0 / (12 * jnp.pi * eta_safe**2 * one_minus_eta**2)
                + 2.0 / (12 * jnp.pi * eta_safe * one_minus_eta**3)
            )

            dphi_dn3 = (
                n0 / one_minus_eta
                + (n1 * n2 - n1_dot_n2) / one_minus_eta**2
                + dphi3_coeff_deta * n2**3
                - dphivec_coeff_deta * n2 * n2_dot_n2
            )

            dphi_dn1_vec = tuple(-n2_vec[i] / one_minus_eta for i in range(3))
            dphi_dn2_vec = tuple(
                -n1_vec[i] / one_minus_eta - 2.0 * phi_vec_coeff * n2 * n2_vec[i]
                for i in range(3)
            )

            # Handle η → 0
            dphi_dn0 = jnp.where(eta < 1e-10, 0.0, dphi_dn0)
            dphi_dn1 = jnp.where(eta < 1e-10, 0.0, dphi_dn1)
            dphi_dn2 = jnp.where(eta < 1e-10, 0.0, dphi_dn2)
            dphi_dn3 = jnp.where(eta < 1e-10, 0.0, dphi_dn3)
        
        return {
            "dphi_dn0": dphi_dn0,
            "dphi_dn1": dphi_dn1,
            "dphi_dn2": dphi_dn2,
            "dphi_dn3": dphi_dn3,
            "dphi_dn1_vec": dphi_dn1_vec,
            "dphi_dn2_vec": dphi_dn2_vec,
        }
    
    def chemical_potential(
        self,
        state: SystemState,
        species_name: str,
    ) -> Float[Array, "nx ny nz"]:
        """
        Compute hard-sphere chemical potential for a species.
        
        μ_hs = k_B T Σ_α ∫ (∂Φ/∂n_α) ω^(α) dr'
        """
        # Get weighted densities
        weighted = self.compute_weighted_densities(state.densities, state.species)
        
        # Get derivatives
        derivs = self.compute_derivatives(weighted)
        
        # Get weight functions for this species
        wf = self.weight_functions[species_name]
        sp = state.get_species(species_name)
        R = sp.radius
        
        # Compute convolutions (using FFT)
        mu_hs = jnp.zeros(state.grid.shape)
        
        # Scalar contributions
        for alpha, omega_fft in [
            ("dphi_dn0", wf.omega0_fft),
            ("dphi_dn1", wf.omega1_fft),
            ("dphi_dn2", wf.omega2_fft),
            ("dphi_dn3", wf.omega3_fft),
        ]:
            deriv_fft = jnp.fft.fftn(derivs[alpha])
            mu_hs = mu_hs + jnp.real(jnp.fft.ifftn(deriv_fft * jnp.conj(omega_fft)))
        
        # Vector contributions
        for i in range(3):
            # n1_vec contribution
            deriv_fft = jnp.fft.fftn(derivs["dphi_dn1_vec"][i])
            omega_fft = wf.omega2_vec_fft[i] / (4 * jnp.pi * R)
            mu_hs = mu_hs + jnp.real(jnp.fft.ifftn(deriv_fft * jnp.conj(omega_fft)))
            
            # n2_vec contribution
            deriv_fft = jnp.fft.fftn(derivs["dphi_dn2_vec"][i])
            omega_fft = wf.omega2_vec_fft[i]
            mu_hs = mu_hs + jnp.real(jnp.fft.ifftn(deriv_fft * jnp.conj(omega_fft)))
        
        return mu_hs
