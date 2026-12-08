"""
1D MFMT (White Bear Modified FMT) for planar slab geometry.

Uses planar-projected weight functions with boundary-correct zero-padded FFT
to correctly model hard-wall confinement (Lian et al. 2016, Rosenfeld 1989).

For a 1D slab with density ρ(z) and hard wall at z=0:
  - Ion centres cannot approach within R=σ/2 of the wall (geometric exclusion).
  - FMT convolution must see ρ=0 for z<0 (zero-pad on left).
  - Right boundary uses the reservoir density (open BCs) or 0 (closed BCs).

Back-convolution boundary conditions:
  - Left (wall): ξ = 0 (no fluid behind the wall — hard wall is correct).
  - Right (reservoir): ξ = ξ_bulk so that μ_hs is flat at z → L for open BCs.
    Using zeros on the right creates a spurious FMT well at z=L that attracts
    ions and inflates Q_eq by ~2×.

Planar-projected 1D weight functions for sphere radius R (σ=1):
  ω3(z) = π(R² − z²) Θ(R − |z|)       [volume — sphere cross-section area]
  ω2(z) = 2πR Θ(R − |z|)              [surface — sphere perimeter]
  ω1(z) = (1/2) Θ(R − |z|)
  ω0(z) = (1/2R) Θ(R − |z|)
  ωV2(z) = 2πz Θ(R − |z|)             [vector, antisymmetric]
  ωV1(z) = (z/2R) Θ(R − |z|)          [vector, antisymmetric]

Reference:
  Lian et al., Phys. Chem. Chem. Phys. 18, 18110 (2016) — Eqs. 6–12.
  Roth et al., J. Phys.: Condens. Matter 14, 12063 (2002) — White Bear FMT.
"""

from typing import Callable, Tuple

import numpy as np
import jax
import jax.numpy as jnp
from jax import jit


def make_fmt1d(
    nx: int,
    dx: float,
    R: float = 0.5,
    rho_bulk_right: float = 0.0,
) -> Callable:
    """
    Build boundary-correct 1D MFMT chemical potential function.

    Parameters
    ----------
    nx, dx : grid size and spacing (domain [0, nx*dx])
    R      : hard-sphere radius in σ units (default 0.5 for diameter σ=1)
    rho_bulk_right : density used to pad the right ghost zone.
        0.0 → closed BC (hard wall at z = L)
        ρ_bulk → open BC (grand-canonical reservoir at z = L)

    Returns
    -------
    mu_hs : Callable
        mu_hs(rho_plus, rho_minus) → (mu_plus, mu_minus)
        Both inputs/outputs are 1D arrays of length nx.
    """
    n_half = int(R / dx) + 2        # ghost cells on each side
    N_pad  = nx + 2 * n_half        # total padded length

    # ------------------------------------------------------------------
    # Build discrete 1D weight arrays (kernel[j] = ω(j*dx) * dx)
    # The factor dx converts the Riemann sum to a continuous integral.
    # ------------------------------------------------------------------
    w3  = np.zeros(N_pad)   # ω3  (even, real)
    w2  = np.zeros(N_pad)   # ω2  (even, real)
    w1  = np.zeros(N_pad)   # ω1  (even, real)
    w0  = np.zeros(N_pad)   # ω0  (even, real)
    wV2 = np.zeros(N_pad)   # ωV2 (odd, zero at j=0)
    wV1 = np.zeros(N_pad)   # ωV1 (odd, zero at j=0)

    for j in range(n_half + 1):
        z = j * dx
        if z >= R:
            continue
        w3_val  = np.pi * (R**2 - z**2) * dx
        w2_val  = 2.0 * np.pi * R * dx
        w1_val  = 0.5 * dx
        w0_val  = 0.5 / R * dx
        wV2_val = 2.0 * np.pi * z * dx
        wV1_val = z / (2.0 * R) * dx

        w3[j] += w3_val
        w2[j] += w2_val
        w1[j] += w1_val
        w0[j] += w0_val
        if j > 0:                   # symmetric for even weights
            w3[N_pad - j]  += w3_val
            w2[N_pad - j]  += w2_val
            w1[N_pad - j]  += w1_val
            w0[N_pad - j]  += w0_val
            wV2[j]          = +wV2_val   # antisymmetric: +z at j
            wV2[N_pad - j]  = -wV2_val   # antisymmetric: -z at -j
            wV1[j]          = +wV1_val
            wV1[N_pad - j]  = -wV1_val

    # Pre-compute FFTs of kernels (stored as JAX arrays)
    w3_fft  = jnp.array(np.fft.rfft(w3))
    w2_fft  = jnp.array(np.fft.rfft(w2))
    w1_fft  = jnp.array(np.fft.rfft(w1))
    w0_fft  = jnp.array(np.fft.rfft(w0))
    wV2_fft = jnp.array(np.fft.rfft(wV2))
    wV1_fft = jnp.array(np.fft.rfft(wV1))

    # ------------------------------------------------------------------
    # Bulk ξ values for right-boundary back-convolution padding.
    # At bulk (uniform ρ_tot = 2*rho_bulk_right), nV1 = nV2 = 0.
    # ∫ω3 = (4/3)πR³,  ∫ω2 = 4πR²,  ∫ω1 = R,  ∫ω0 = 1
    # ------------------------------------------------------------------
    rho_tot_bulk = 2.0 * rho_bulk_right
    eta_b = rho_tot_bulk * (4.0 / 3.0) * np.pi * R**3
    n2_b  = rho_tot_bulk * 4.0 * np.pi * R**2
    n1_b  = rho_tot_bulk * R
    n0_b  = rho_tot_bulk

    if eta_b < 1e-15:
        xi0_b = xi1_b = xi2_b = xi3_b = 0.0
    else:
        one_m_eta_b = 1.0 - eta_b
        log_b = np.log(one_m_eta_b)
        f_b = log_b / eta_b + 1.0 / one_m_eta_b**2
        g_num_b = 1.0 - 3.0 * eta_b + one_m_eta_b**2
        g_b = (log_b / (18.0 * np.pi * eta_b**2)
               + g_num_b / (36.0 * np.pi * eta_b**2 * one_m_eta_b**3))
        xi0_b = float(-log_b)
        xi1_b = float(n2_b / one_m_eta_b)
        xi2_b = float(n1_b / one_m_eta_b + f_b * n2_b**2 / (12.0 * np.pi * eta_b))
        xi3_b = float(n0_b / one_m_eta_b + n1_b * n2_b / one_m_eta_b**2
                      - g_b * n2_b**3)

    # Right-pad arrays for back-convolution (scalar × ones; zero for vectors)
    pad_right_xi0  = jnp.ones(n_half) * xi0_b
    pad_right_xi1  = jnp.ones(n_half) * xi1_b
    pad_right_xi2  = jnp.ones(n_half) * xi2_b
    pad_right_xi3  = jnp.ones(n_half) * xi3_b
    pad_right_xiV  = jnp.zeros(n_half)          # nV1=nV2=0 at bulk

    # Padding arrays for forward convolution
    zeros_left = jnp.zeros(n_half)
    pad_tot    = jnp.ones(n_half) * (2.0 * rho_bulk_right)

    # ------------------------------------------------------------------
    # Forward convolution helper (weighted density)
    # ------------------------------------------------------------------
    def _fwd_conv(rho_ext: jnp.ndarray, kernel_fft: jnp.ndarray) -> jnp.ndarray:
        return jnp.fft.irfft(jnp.fft.rfft(rho_ext) * kernel_fft, n=N_pad)[n_half:n_half + nx]

    # ------------------------------------------------------------------
    # Back-convolution helper (chemical potential)
    #
    # μ_hs(z) = Σ_α ∫ ξ_α(z') ω_α(z'−z) dz'
    #         = IFFT(FFT(ξ_ext) × conj(kernel_fft))
    #
    # Boundary padding:
    #   left  = zeros (hard wall: no fluid behind wall)
    #   right = ξ_bulk (reservoir: transparent to FMT)
    # ------------------------------------------------------------------
    def _back_conv(
        xi: jnp.ndarray,
        kernel_fft: jnp.ndarray,
        pad_right: jnp.ndarray,
    ) -> jnp.ndarray:
        xi_ext = jnp.concatenate([zeros_left, xi, pad_right])
        return jnp.fft.irfft(
            jnp.fft.rfft(xi_ext) * jnp.conj(kernel_fft), n=N_pad
        )[n_half:n_half + nx]

    # ------------------------------------------------------------------
    # Main function
    # ------------------------------------------------------------------
    @jit
    def mu_hs(
        rho_plus: jnp.ndarray,
        rho_minus: jnp.ndarray,
    ) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """
        Compute White Bear MFMT chemical potential for both species.

        For equal-diameter ions, both species contribute to the same set
        of weighted densities; ∂Φ/∂ρ± is the same function evaluated at
        the total density field.

        Returns (mu_plus, mu_minus) — both equal for equal diameters.
        """
        rho_p = jnp.maximum(rho_plus,  1e-15)
        rho_m = jnp.maximum(rho_minus, 1e-15)
        rho_tot = rho_p + rho_m

        # Pad total density: left = 0 (hard wall), right = 2×ρ_bulk (reservoir)
        rho_ext = jnp.concatenate([zeros_left, rho_tot, pad_tot])

        # ── Weighted densities ─────────────────────────────────────────
        n3  = _fwd_conv(rho_ext, w3_fft)
        n2  = _fwd_conv(rho_ext, w2_fft)
        n1  = _fwd_conv(rho_ext, w1_fft)
        n0  = _fwd_conv(rho_ext, w0_fft)
        nV2 = _fwd_conv(rho_ext, wV2_fft)
        nV1 = _fwd_conv(rho_ext, wV1_fft)

        # ── White Bear MFMT ξ functions (= ∂Φ/∂n_α) ──────────────────
        eta         = jnp.clip(n3, 0.0, 0.999)
        one_m_eta   = 1.0 - eta
        log_term    = jnp.log(one_m_eta)
        eta_s       = jnp.where(eta < 1e-10, 1e-10, eta)

        nV2_sq      = nV2 * nV2
        nV1V2       = nV1 * nV2

        # f(η) = ln(1−η)/η + 1/(1−η)²   (appears in ξ2, ξV2)
        f = jnp.where(eta < 1e-10, -1.0, log_term / eta_s + 1.0 / one_m_eta**2)

        # g(η) appears in ξ3
        g_num = 1.0 - 3.0 * eta_s + one_m_eta**2
        g = jnp.where(
            eta < 1e-10, 0.0,
            log_term / (18.0 * jnp.pi * eta_s**2)
            + g_num / (36.0 * jnp.pi * eta_s**2 * one_m_eta**3),
        )

        xi0  = jnp.where(eta < 1e-10, 0.0, -log_term)
        xi1  = jnp.where(eta < 1e-10, 0.0, n2 / one_m_eta)
        xi2  = jnp.where(eta < 1e-10, 0.0,
               n1 / one_m_eta + f * (n2**2 - nV2_sq) / (12.0 * jnp.pi * eta_s))
        xi3  = jnp.where(eta < 1e-10, 0.0,
               n0 / one_m_eta + (n1 * n2 - nV1V2) / one_m_eta**2
               - g * (n2**3 - 3.0 * n2 * nV2_sq))
        xiV2 = jnp.where(eta < 1e-10, 0.0,
               -nV1 / one_m_eta + f * n2 * nV2 / (6.0 * jnp.pi * eta_s))
        xiV1 = jnp.where(eta < 1e-10, 0.0, -nV2 / one_m_eta)

        # ── Back-convolve ξ with ω to get μ_hs ─────────────────────────
        # Right padding uses bulk ξ values so μ_hs is flat at the reservoir
        # boundary (open BCs). For closed BCs all pad_right_xi* = 0.
        mu = (
            _back_conv(xi0,  w0_fft,  pad_right_xi0)
            + _back_conv(xi1,  w1_fft,  pad_right_xi1)
            + _back_conv(xi2,  w2_fft,  pad_right_xi2)
            + _back_conv(xi3,  w3_fft,  pad_right_xi3)
            + _back_conv(xiV1, wV1_fft, pad_right_xiV)
            + _back_conv(xiV2, wV2_fft, pad_right_xiV)
        )

        return mu, mu   # same μ_hs for + and − (equal diameters)

    return mu_hs
