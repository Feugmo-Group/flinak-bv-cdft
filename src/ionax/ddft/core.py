"""
Core DDFT Module — Lian et al. 2016

Dynamic DFT for EDL charging kinetics of ionic liquids.
Physical model: MFMT (cdft/) + MSA (local, reduced units) + square-well dispersion.

Reference: Lian, Zhao, Liu & Wu, J. Chem. Phys. 145, 204707 (2016)

All quantities in reduced units: σ=1, kT=1, τ_D = σ²/D.
"""

import jax
import jax.numpy as jnp
from jax import jit
import numpy as np
from typing import Dict, Tuple, Optional, NamedTuple, Callable
from functools import partial
from ionax.ddft.fmt1d import make_fmt1d
from ionax.cdft.msa_nonlocal import make_mu_ec_1d

jax.config.update("jax_enable_x64", True)


# =============================================================================
# State and Parameters
# =============================================================================

class DDFTState(NamedTuple):
    """State vector for DDFT simulation (1D slab geometry)."""
    rho_plus: jnp.ndarray    # Cation density [ρσ³]
    rho_minus: jnp.ndarray   # Anion density [ρσ³]
    psi: jnp.ndarray         # Electrostatic potential [kT/e]
    time: float              # Current time [τ_D]


class SystemParams(NamedTuple):
    """Physical system parameters in reduced units (σ=kT=e=1)."""
    sigma: float = 1.0           # Ion diameter [σ] — always 1 in reduced units
    valence: int = 1             # Ion valence |z|
    lB_star: float = 1.834       # Reduced Bjerrum length l_B/σ
    rho_bulk: float = 0.125      # Bulk number density [ρσ³]
    L: float = 24.0              # Slab width [σ]
    psi_left: float = 0.0        # Left electrode potential [kT/e] (set at t=0+)
    psi_right: float = 0.0       # Right electrode potential [kT/e]
    epsilon_ii: float = 0.0      # Ion-ion square-well depth [kT]
    epsilon_wall: float = 0.0    # Ion-wall square-well depth [kT] (both species)
    epsilon_wall_plus: float = 0.0   # Cation-wall well depth [kT] (overrides epsilon_wall)
    epsilon_wall_minus: float = 0.0  # Anion-wall well depth [kT] (overrides epsilon_wall)
    msa_nonlocal: bool = False       # Use full nonlocal MSA Δc^EC kernel instead of the
                                     # local bulk-MSA formula (mu_msa_1d). Default False
                                     # keeps legacy behavior.


class GridParams(NamedTuple):
    """Numerical grid parameters."""
    nx: int = 256


class TimeParams(NamedTuple):
    """Time integration parameters."""
    dt: float = 0.001
    t_final: float = 20.0
    save_every: int = 100
    adaptive: bool = False
    dt_min: float = 1e-6
    dt_max: float = 0.1
    rtol: float = 1e-4
    atol: float = 1e-6


def compute_grid(sys: SystemParams, grid: GridParams) -> Dict:
    """Compute grid arrays and Debye screening quantities."""
    nx = grid.nx
    L = sys.L
    dx = L / (nx - 1)
    x = jnp.linspace(0, L, nx)
    kappa = jnp.sqrt(8.0 * jnp.pi * sys.lB_star * sys.rho_bulk * sys.valence**2)
    lambda_D = 1.0 / kappa
    tau_RC = L * lambda_D / 2.0
    return {
        'x': x, 'dx': dx,
        'kappa': float(kappa), 'lambda_D': float(lambda_D), 'tau_RC': float(tau_RC),
        'nx': nx, 'L': L,
    }


# =============================================================================
# Poisson Solver — Thomas algorithm (Dirichlet BCs)
# =============================================================================

@jit
def solve_poisson_thomas(
    rho_c: jnp.ndarray,
    dx: float,
    lB: float,
    psi_left: float,
    psi_right: float,
) -> jnp.ndarray:
    """
    Solve 1D Poisson equation with Dirichlet BCs using the Thomas algorithm.

    -d²ψ/dz² = 4π l_B ρ_c       (in reduced units)

    Uses jax.lax.scan for JAX-compatible tridiagonal solve.
    """
    nx = len(rho_c)
    source = -4.0 * jnp.pi * lB * rho_c
    n = nx - 2  # interior points

    rhs = source[1:-1] * dx**2
    rhs = rhs.at[0].add(-psi_left)
    rhs = rhs.at[-1].add(-psi_right)

    # Tridiagonal: a_i = c_i = 1, b_i = -2
    b = -2.0 * jnp.ones(n)
    c_diag = jnp.ones(n)
    d = rhs

    # Forward sweep
    c_star = jnp.zeros(n)
    d_star = jnp.zeros(n)
    c_star = c_star.at[0].set(c_diag[0] / b[0])
    d_star = d_star.at[0].set(d[0] / b[0])

    def forward_sweep(carry, i):
        c_s, d_s = carry
        denom = b[i] - c_s[i - 1]
        denom = jnp.where(jnp.abs(denom) < 1e-14, jnp.sign(denom + 1e-15) * 1e-14, denom)
        c_s = c_s.at[i].set(c_diag[i] / denom)
        d_s = d_s.at[i].set((d[i] - d_s[i - 1]) / denom)
        return (c_s, d_s), None

    (c_star, d_star), _ = jax.lax.scan(forward_sweep, (c_star, d_star), jnp.arange(1, n))

    # Back substitution
    x = jnp.zeros(n)
    x = x.at[-1].set(d_star[-1])

    def back_sub(x_arr, i):
        x_arr = x_arr.at[i].set(d_star[i] - c_star[i] * x_arr[i + 1])
        return x_arr, None

    x, _ = jax.lax.scan(back_sub, x, jnp.arange(n - 2, -1, -1))

    return jnp.concatenate([jnp.array([psi_left]), x, jnp.array([psi_right])])


# =============================================================================
# MSA Electrostatic Correlation (local, reduced units)
# =============================================================================

def mu_msa_1d(
    rho_plus: jnp.ndarray,
    rho_minus: jnp.ndarray,
    lB_star: float,
    valence: int,
    rho_bulk_ref: Optional[float] = None,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """
    MSA excess chemical potential in reduced units (σ=1).

    βμ_msa = -l_B* z² Γ / (1 + Γ)   [σ=1 → Γσ = Γ]

    Screening parameter: Γ = [√(1 + κ²) - 1] / 2
    where κ² = 4π l_B* (ρ+ + ρ-) z²

    Subtracts bulk value so μ_msa → 0 as ρ → ρ_bulk.

    Parameters
    ----------
    rho_bulk_ref : float, optional
        Explicit bulk density for one species. When None, uses the array midpoint
        (correct for full closed-domain). For open BCs (half-domain), pass
        sys.rho_bulk so the reference is always the true reservoir density.
    """
    z = float(valence)
    rho_total = jnp.maximum(rho_plus + rho_minus, 1e-30)

    kappa_sq = 4.0 * jnp.pi * lB_star * rho_total * z**2
    Gamma = (jnp.sqrt(1.0 + kappa_sq) - 1.0) / 2.0

    mu_el = -lB_star * z**2 * Gamma / (1.0 + Gamma)

    # Bulk reference: explicit or inferred from array midpoint
    if rho_bulk_ref is not None:
        rho_bulk_total = 2.0 * rho_bulk_ref   # symmetric electrolyte
    else:
        rho_bulk_total = rho_plus[len(rho_plus) // 2] + rho_minus[len(rho_minus) // 2]
    kappa_sq_bulk = 4.0 * jnp.pi * lB_star * rho_bulk_total * z**2
    Gamma_bulk = (jnp.sqrt(1.0 + kappa_sq_bulk) - 1.0) / 2.0
    mu_el_bulk = -lB_star * z**2 * Gamma_bulk / (1.0 + Gamma_bulk)

    delta_mu = mu_el - mu_el_bulk
    return delta_mu, delta_mu  # same for + and - in symmetric case


# =============================================================================
# Square-well Dispersion (mean-field, 1D planar-projected kernel)
# =============================================================================

def _make_sw_conv(
    nx: int,
    dx: float,
    sigma_r: float = 1.0,
    rho_bulk_right: float = 0.0,
) -> Callable:
    """
    Build a boundary-correct square-well dispersion convolution function.

    Avoids the periodic-FFT wrap-around that corrupts μ_sw near the walls.

    For a 3D square-well φ(r) = -ε for σ < r < 2σ, the planar projection:
      w(Δz) = 3πσ²          for |Δz| < σ
              π(4σ² - Δz²)  for σ ≤ |Δz| < 2σ
              0              for |Δz| ≥ 2σ

    Boundary conditions encoded in the padding:
      left  (z < 0):   zeros  — wall BC (no ions outside domain)
      right (z > L):   rho_bulk_right — wall BC (0) or reservoir BC (ρ_bulk)

    Parameters
    ----------
    nx, dx : grid size and spacing
    sigma_r : ion diameter in reduced units (default 1)
    rho_bulk_right : density used to pad the right side.
        0.0  → closed BC (impenetrable wall at z = L)
        ρ_bulk → open BC (grand-canonical reservoir at z = L)
    """
    # Kernel half-width in grid points (supports |Δz| ≤ 2σ)
    n_half = int(2.0 * sigma_r / dx) + 2
    N_pad = nx + 2 * n_half

    # Build the kernel in FFT-wrap convention on the padded grid
    w_arr = np.zeros(N_pad)
    for j in range(n_half + 1):
        dz = j * dx
        if dz < sigma_r:
            wval = 3.0 * np.pi * sigma_r ** 2 * dx
        elif dz < 2.0 * sigma_r:
            wval = np.pi * (4.0 * sigma_r ** 2 - dz ** 2) * dx
        else:
            wval = 0.0
        w_arr[j] += wval
        if j > 0:
            w_arr[N_pad - j] += wval  # symmetric, negative displacement

    kernel_fft = jnp.array(np.fft.rfft(w_arr))
    zeros_left = jnp.zeros(n_half)
    pad_right = jnp.ones(n_half) * rho_bulk_right

    @jit
    def _conv(rho: jnp.ndarray, epsilon: float) -> jnp.ndarray:
        rho_ext = jnp.concatenate([zeros_left, rho, pad_right])
        rho_fft = jnp.fft.rfft(rho_ext)
        conv = jnp.fft.irfft(rho_fft * kernel_fft, n=N_pad)
        return -epsilon * conv[n_half: n_half + nx]

    return _conv


def sw_dispersion_mu(
    rho: jnp.ndarray,
    sw_kernel_fft: jnp.ndarray,
    epsilon: float,
) -> jnp.ndarray:
    """
    Periodic-FFT square-well convolution (kept for backwards compatibility).

    Use ``_make_sw_conv`` for physically correct wall/reservoir BCs.
    """
    if abs(epsilon) < 1e-30:
        return jnp.zeros_like(rho)
    rho_fft = jnp.fft.rfft(rho)
    return -epsilon * jnp.fft.irfft(rho_fft * sw_kernel_fft, n=len(rho))


# =============================================================================
# Wall-ion Dispersion Potential (Lian 2016 Eq. 21)
# =============================================================================

def wall_dispersion_potential(
    x: jnp.ndarray,
    L: float,
    epsilon_wall: float,
    sigma_r: float = 1.0,
    left_only: bool = False,
) -> jnp.ndarray:
    """
    Ion-wall square-well external potential.

    V_wall(z) = -ε_w  for σ/2 < z < σ  (contact layer near left wall)
               = -ε_w  for L-σ < z < L-σ/2  (contact layer near right wall, physical walls only)
               = 0     otherwise

    Set left_only=True for open-BC (half-domain) simulations where the right
    boundary is a reservoir midplane rather than a physical wall.
    """
    if abs(epsilon_wall) < 1e-30:
        return jnp.zeros_like(x)

    near_left = (x > sigma_r / 2.0) & (x < sigma_r)
    if left_only:
        return jnp.where(near_left, -epsilon_wall, 0.0)
    near_right = (x > L - sigma_r) & (x < L - sigma_r / 2.0)
    return jnp.where(near_left | near_right, -epsilon_wall, 0.0)


# =============================================================================
# RHS function factory — uses MFMT from cdft/
# =============================================================================

def make_rhs(
    sys: SystemParams,
    grid_data: Dict,
    use_mfmt: bool = True,
    use_msa: bool = True,
    use_dispersion: bool = True,
    use_warp: bool = False,
    open_bcs: bool = False,
) -> Callable:
    """
    Build the DDFT RHS function for the Lian 2016 ionic liquid model.

    ∂ρ±/∂t = ∇·(ρ± ∇μ±)

    μ± = ln(ρ±/ρ_bulk) ± z ψ + μ_MFMT ± μ_MSA + μ_SW + V_wall

    Parameters
    ----------
    sys : SystemParams
        Physical parameters (σ=1 reduced units).
    grid_data : dict
        Output of ``compute_grid``.
    use_mfmt : bool
        Include MFMT hard-sphere excess (default True).
    use_msa : bool
        Include MSA electrostatic correlation (default True).
    use_dispersion : bool
        Include square-well ion-ion dispersion (default True).
    open_bcs : bool
        If True, pin the last grid point to bulk density (Dirichlet BC at
        the midplane — reservoir/grand-canonical boundary). This allows
        non-conserved particle number and reproduces the charge overshoot
        reported in Lian 2016 Fig 4. Requires the grid to span [0, L/2]
        with ``sys.psi_right = 0`` (midplane at ground potential).

    Returns
    -------
    Callable
        rhs(state) → (drho_plus, drho_minus, psi)
    """
    nx = grid_data['nx']
    dx = grid_data['dx']
    L = grid_data['L']
    x = grid_data['x']
    lB = sys.lB_star   # l_B/σ = l_B in σ=1 units
    z_val = sys.valence
    rho_bulk = sys.rho_bulk
    sigma_r = sys.sigma

    # ── Square-well + MFMT convolutions (boundary-correct, non-periodic) ────
    # Pad left with zeros (wall at z=0), right with ρ_bulk (reservoir, open BCs)
    # or zeros (wall, closed BCs).
    _rho_bulk_right = rho_bulk if open_bcs else 0.0
    _sw_conv  = _make_sw_conv(nx, dx, sigma_r=sigma_r, rho_bulk_right=_rho_bulk_right)
    _fmt1d    = make_fmt1d(nx, dx, R=sigma_r / 2.0, rho_bulk_right=_rho_bulk_right)

    # ── Nonlocal MSA Δc^EC kernel (optional, sys.msa_nonlocal) ──────────────
    # Full Waisman-Lebowitz/Blum restricted-MSA direct-correlation functional
    # (Frischknecht 2014 Eqs. A10-A12); couples to the charge deviation with
    # a compact-support planar kernel. Zero charge-deviation padding is exact
    # for a symmetric electrolyte at both wall and reservoir boundaries.
    _msa_nl = None
    if use_msa and getattr(sys, 'msa_nonlocal', False):
        _msa_nl = make_mu_ec_1d(
            nx, dx, lB_star=lB, valence=z_val, rho_bulk=rho_bulk, d=sigma_r,
        )

    # ── Wall potential (time-independent external field, per species) ─────────
    # epsilon_wall_plus/minus override epsilon_wall when nonzero.
    _ew_p = sys.epsilon_wall_plus  if abs(sys.epsilon_wall_plus)  > 1e-30 else sys.epsilon_wall
    _ew_m = sys.epsilon_wall_minus if abs(sys.epsilon_wall_minus) > 1e-30 else sys.epsilon_wall
    V_wall_p = wall_dispersion_potential(x, L, _ew_p, sigma_r, left_only=open_bcs)
    V_wall_m = wall_dispersion_potential(x, L, _ew_m, sigma_r, left_only=open_bcs)

    # Hard-wall exclusion mask: ion centres at z < R = σ/2 are inside the wall.
    # We force ρ = 0 there by masking both the input to FMT/MSA/SW and the output
    # time derivative.  This avoids the large μ-gradient instability that a
    # repulsive potential creates at the z=R interface.
    _phys = x >= sigma_r / 2.0   # True for physically allowed positions (z ≥ R)

    # ── RHS function ─────────────────────────────────────────────────────────
    @jit
    def rhs(state: DDFTState) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        # Enforce ρ = 0 in excluded zone (z < R); small floor avoids log(0).
        rho_p = jnp.where(_phys, jnp.maximum(state.rho_plus,  1e-15), 1e-15)
        rho_m = jnp.where(_phys, jnp.maximum(state.rho_minus, 1e-15), 1e-15)

        # 1. Poisson
        rho_c = z_val * (rho_p - rho_m)
        psi = solve_poisson_thomas(rho_c, dx, lB, sys.psi_left, sys.psi_right)

        # 2. MFMT hard-sphere excess (boundary-correct 1D planar-projected FMT)
        if use_mfmt:
            mu_hs_p, mu_hs_m = _fmt1d(rho_p, rho_m)
        else:
            mu_hs_p = jnp.zeros(nx)
            mu_hs_m = jnp.zeros(nx)

        # 3. MSA electrostatic correlation
        #    Either the full nonlocal Δc^EC convolution (sys.msa_nonlocal) or
        #    the legacy local bulk-MSA formula.
        if _msa_nl is not None:
            mu_msa_p, mu_msa_m = _msa_nl(rho_p, rho_m)
        elif use_msa:
            mu_msa_p, mu_msa_m = mu_msa_1d(
                rho_p, rho_m, lB, z_val,
                rho_bulk_ref=(rho_bulk if open_bcs else None),
            )
        else:
            mu_msa_p = mu_msa_m = jnp.zeros(nx)

        # 4. Square-well ion-ion dispersion (Lian 2016: same-type only, ε_+- = 0)
        #    ε_++ = ε_-- = ε_ii;  cation-anion dispersion is zero.
        #    Each species couples to its OWN density (same-species attraction).
        #    Uses boundary-correct convolution (_sw_conv) with wall/reservoir BCs.
        if use_dispersion and abs(sys.epsilon_ii) > 1e-30:
            mu_sw_p = _sw_conv(rho_p, 0.5 * sys.epsilon_ii)
            mu_sw_m = _sw_conv(rho_m, 0.5 * sys.epsilon_ii)
        else:
            mu_sw_p = mu_sw_m = jnp.zeros(nx)

        # 5. Total electrochemical potential (per-species wall potentials)
        #    μ± = ln(ρ±/ρ_bulk) ± z ψ + μ_ex + V_wall±
        mu_p = (jnp.log(rho_p / rho_bulk) + z_val * psi
                + mu_hs_p + mu_msa_p + mu_sw_p + V_wall_p)
        mu_m = (jnp.log(rho_m / rho_bulk) - z_val * psi
                + mu_hs_m + mu_msa_m + mu_sw_m + V_wall_m)

        # 6. Flux at half-integer faces: J_{i+1/2} = -ρ_{i+1/2} * Δμ/Δz
        #    Face-centred averages avoid the double-centre stencil that decouples
        #    odd/even nodes.  Wall fluxes J_{-1/2} = J_{nx-1/2} = 0 (no-penetration).
        dmu_p = (mu_p[1:] - mu_p[:-1]) / dx           # shape (nx-1,): Δμ at each face
        dmu_m = (mu_m[1:] - mu_m[:-1]) / dx
        rho_p_face = 0.5 * (rho_p[:-1] + rho_p[1:])   # face-centred density
        rho_m_face = 0.5 * (rho_m[:-1] + rho_m[1:])
        J_p_half = -rho_p_face * dmu_p                 # shape (nx-1,): interior fluxes
        J_m_half = -rho_m_face * dmu_m

        # Zero flux on any face that touches the excluded zone (z < R).
        # log(1e-15 / rho_bulk) ≈ -33 kT at excluded nodes, creating a large
        # gradient at the z=R interface face that blows up the first physical
        # point.  This mask enforces the hard-wall no-flux BC at z=R.
        _phys_face = _phys[:-1] & _phys[1:]
        J_p_half = jnp.where(_phys_face, J_p_half, 0.0)
        J_m_half = jnp.where(_phys_face, J_m_half, 0.0)

        # 7. Continuity: ∂ρ/∂t = -(J_{i+1/2} - J_{i-1/2})/dx
        #    Left wall (z=0): no-flux always → J_{-1/2} = 0.
        #    Right boundary: no-flux wall (closed BCs) OR open midplane reservoir.
        J_p_R = jnp.concatenate([J_p_half, jnp.array([0.0])])
        J_p_L = jnp.concatenate([jnp.array([0.0]), J_p_half])
        drho_p = -(J_p_R - J_p_L) / dx

        J_m_R = jnp.concatenate([J_m_half, jnp.array([0.0])])
        J_m_L = jnp.concatenate([jnp.array([0.0]), J_m_half])
        drho_m = -(J_m_R - J_m_L) / dx

        # Zero time derivative in excluded zone (z < R) so density stays at
        # its initial value (≈0) and never evolves into the wall.
        drho_p = jnp.where(_phys, drho_p, 0.0)
        drho_m = jnp.where(_phys, drho_m, 0.0)

        # Open BCs: pin midplane (last node) to bulk density by zeroing its
        # time derivative.  ρ[-1] was initialized to ρ_bulk and stays there,
        # acting as a grand-canonical reservoir (Lian 2016 boundary condition).
        if open_bcs:
            drho_p = drho_p.at[-1].set(0.0)
            drho_m = drho_m.at[-1].set(0.0)

        return drho_p, drho_m, psi

    return rhs


# Alias for backwards compatibility
make_rhs_lian2016 = make_rhs


# =============================================================================
# Export
# =============================================================================

__all__ = [
    'DDFTState',
    'SystemParams',
    'GridParams',
    'TimeParams',
    'compute_grid',
    'solve_poisson_thomas',
    'mu_msa_1d',
    'sw_dispersion_mu',
    '_make_sw_conv',
    'wall_dispersion_potential',
    'make_rhs',
    'make_rhs_lian2016',
]
