"""
Linear solvers for elliptic PDEs in PNP-cDFT.

Two NP solvers are provided:
  1. solve_slotboom_cg:  Slotboom transform + CG (symmetric, works for moderate
     potentials |φ| < ~30 kT/e).
  2. solve_np_scharfetter_gummel:  Scharfetter-Gummel flux discretization +
     BiCGSTAB (unsymmetric, robust for arbitrarily large potentials).  This is
     the default for the Gummel solver and the one needed for Meng 2014 at
     M ≥ 50.
"""

from functools import partial

import jax
import jax.numpy as jnp
from jax import jit
from jaxtyping import Array, Float

from ionax.numerics.convolution import diffusion_operator

# Attempt to use fused Warp SG kernel on CUDA; fall back to JAX if unavailable.
try:
    from ionax.warp_backend import WARP_AVAILABLE, fused_sg_operator as _warp_sg
    _USE_WARP_SG = WARP_AVAILABLE
except ImportError:
    _USE_WARP_SG = False
    _warp_sg = None


# ============================================================================
# Bernoulli function: B(x) = x / (exp(x) - 1)
# ============================================================================

@jit
def bernoulli(x: Float[Array, "..."]) -> Float[Array, "..."]:
    """
    Bernoulli function B(x) = x / (exp(x) - 1), numerically stable.

    Properties:
      B(0)  = 1
      B(x)  → x exp(-x) → 0   as x → +∞
      B(x)  → -x               as x → -∞
      B(-x) = B(x) + x         (useful identity)

    Used in Scharfetter-Gummel flux discretization.
    """
    # Three regimes for numerical stability:
    abs_x = jnp.abs(x)

    # 1. Small |x|: Taylor series B(x) = 1 - x/2 + x²/12 - x⁴/720
    small = abs_x < 1e-4
    taylor = 1.0 - x / 2.0 + x ** 2 / 12.0

    # 2. Normal range: use expm1 for accuracy near 0
    normal = x / jnp.expm1(jnp.where(small, 1.0, x))  # avoid 0/0

    # 3. Large positive x: B(x) = x * exp(-x) (exponentially small)
    #    Large negative x: B(x) = -x (dominant term)
    large_pos = x > 500.0
    large_neg = x < -500.0

    result = jnp.where(small, taylor, normal)
    result = jnp.where(large_pos, 0.0, result)  # x*exp(-x) → 0
    result = jnp.where(large_neg, -x, result)
    return result


# ============================================================================
# Scharfetter-Gummel NP solver
# ============================================================================

def _sg_operator(
    rho: Float[Array, "nx ny nz"],
    V: Float[Array, "nx ny nz"],
    D: float,
    dx: float,
    dy: float,
    dz: float,
    use_warp: bool = None,
) -> Float[Array, "nx ny nz"]:
    """
    Positive-definite Scharfetter-Gummel operator: A ρ  where  A ρ = 0  is
    the steady-state NP equation  ∇·J = 0  with J = −D(∇ρ + ρ ∇V).

    ``use_warp=None`` inherits the module-level ``_USE_WARP_SG`` flag (auto-detect
    Warp at import time).  Pass ``use_warp=True/False`` explicitly to override —
    this is how ``ComputeConfig.use_warp`` from the config file propagates down.
    """
    _use = _USE_WARP_SG if use_warp is None else use_warp
    if _use:
        try:
            import jax
            if any(str(d).startswith("cuda") for d in jax.devices()):
                return _warp_sg(rho, V, D, dx, dy, dz)
        except Exception:
            pass  # fall through to JAX path

    def _dir_contrib(rho, V, axis, h):
        dV_p = jnp.roll(V, -1, axis=axis) - V
        F_p = D / h * (
            bernoulli(-dV_p) * jnp.roll(rho, -1, axis=axis)
            - bernoulli(dV_p) * rho
        )
        dV_m = V - jnp.roll(V, 1, axis=axis)
        F_m = D / h * (
            bernoulli(-dV_m) * rho
            - bernoulli(dV_m) * jnp.roll(rho, 1, axis=axis)
        )
        return -(F_p - F_m) / h

    return (
        _dir_contrib(rho, V, 0, dx)
        + _dir_contrib(rho, V, 1, dy)
        + _dir_contrib(rho, V, 2, dz)
    )


def solve_np_scharfetter_gummel(
    rho_init: Float[Array, "nx ny nz"],
    V: Float[Array, "nx ny nz"],
    D: float,
    bc_y_low: Float[Array, "nx nz"],
    bc_y_high: Float[Array, "nx nz"],
    dx: float,
    dy: float,
    dz: float,
    maxiter: int = 400,
    tol: float = 1e-8,
    use_warp: bool = None,
) -> Float[Array, "nx ny nz"]:
    """
    Solve the steady-state Nernst-Planck equation

        ∇·J = 0,   J = -D (∇ρ + ρ ∇V)

    with Dirichlet BCs ρ(:,0,:) = bc_y_low, ρ(:,-1,:) = bc_y_high,
    using Scharfetter-Gummel flux discretisation + BiCGSTAB.

    Unlike the Slotboom formulation, this approach only requires exp(ΔV)
    where ΔV is the potential difference between adjacent grid points.
    This makes it robust for arbitrarily large |V|.

    Args:
        rho_init: Initial guess for ρ (full grid).
        V:        Electrochemical driving potential z·φ + μ_ex [kT units].
        D:        Diffusion coefficient (scalar, cm²/s).
        bc_y_low, bc_y_high: Dirichlet BCs at y faces, shape (nx, nz).
        dx, dy, dz: Grid spacings (nm).
        maxiter: Maximum BiCGSTAB iterations.
        tol: Convergence tolerance.

    Returns:
        ρ satisfying ∇·J = 0 with the prescribed BCs.
    """
    shape = rho_init.shape

    # BC array: physical density at boundary
    rho_bc = jnp.zeros(shape)
    rho_bc = rho_bc.at[:, 0, :].set(bc_y_low)
    rho_bc = rho_bc.at[:, -1, :].set(bc_y_high)

    # Interior mask
    is_interior = jnp.ones(shape, dtype=bool)
    is_interior = is_interior.at[:, 0, :].set(False)
    is_interior = is_interior.at[:, -1, :].set(False)

    # RHS: A(ρ_int + ρ_bc) = 0  →  A ρ_int = −A ρ_bc
    rhs_full = -_sg_operator(rho_bc, V, D, dx, dy, dz, use_warp=use_warp)
    rhs = jnp.where(is_interior, rhs_full, 0.0).ravel()

    # Interior-restricted matvec
    def matvec(v_flat: Float[Array, "n"]) -> Float[Array, "n"]:
        v = v_flat.reshape(shape)
        v_ext = jnp.where(is_interior, v, 0.0)
        Av = _sg_operator(v_ext, V, D, dx, dy, dz, use_warp=use_warp)
        return jnp.where(is_interior, Av, 0.0).ravel()

    # Initial guess: interior of (rho_init - rho_bc)
    x0 = jnp.where(is_interior, rho_init - rho_bc, 0.0).ravel()

    # BiCGSTAB solve (handles unsymmetric SG operator)
    x_flat, info = jax.scipy.sparse.linalg.bicgstab(
        matvec, rhs, x0=x0, maxiter=maxiter, tol=tol,
    )

    x_int = jnp.where(is_interior, x_flat.reshape(shape), 0.0)
    rho_out = x_int + rho_bc

    # Enforce positivity (physical density must be > 0)
    return jnp.maximum(rho_out, 1e-30)


def solve_slotboom_cg(
    rho_bar_init: Float[Array, "nx ny nz"],
    D_bar: Float[Array, "nx ny nz"],
    bc_y_low: Float[Array, "nx nz"],
    bc_y_high: Float[Array, "nx nz"],
    dx: float,
    dy: float,
    dz: float,
    maxiter: int = 400,
    tol: float = 1e-8,
    use_preconditioner: bool = True,
) -> Float[Array, "nx ny nz"]:
    """
    Solve -∇·(D̄ ∇ρ̄) = 0 with Dirichlet BCs at y=0 and y=ny-1.

    Uses Poisson-preconditioned CG: the preconditioner M⁻¹ = (-∇²)⁻¹
    (Dirichlet BCs in y, periodic in x,z) removes the grid-size-dependent
    condition number, leaving only κ_eff ~ D̄_max/D̄_min.  This makes CG
    converge in O(√(D̄_max/D̄_min)) iterations regardless of grid size.

    Derivation of the split:
        ρ̄ = ρ̄_int + ρ̄_bc
        A(ρ̄_int + ρ̄_bc) = 0   where A = -∇·(D̄ ∇·)
        A ρ̄_int = -A ρ̄_bc = ∇·(D̄ ∇ρ̄_bc)   (rhs)
        Solve with CG: A_ii x = rhs  (A_ii = interior block of A, SPD).

    Args:
        rho_bar_init: Initial guess for ρ̄ (full grid).
        D_bar:        Transformed diffusion coefficient D̄(r) (full grid).
        bc_y_low:     Dirichlet value ρ̄ at y=0 face, shape (nx, nz).
        bc_y_high:    Dirichlet value ρ̄ at y=ny-1 face, shape (nx, nz).
        dx, dy, dz:   Grid spacings (nm).
        maxiter:      Maximum CG iterations.
        tol:          CG convergence tolerance.
        use_preconditioner: Use Poisson preconditioner (default True).

    Returns:
        ρ̄ satisfying the elliptic equation with the prescribed BCs.
    """
    shape = rho_bar_init.shape
    nx, ny, nz = shape

    # ── BC array: non-zero only at the two y-faces ─────────────────────────
    rho_bc = jnp.zeros(shape)
    rho_bc = rho_bc.at[:, 0, :].set(bc_y_low)
    rho_bc = rho_bc.at[:, -1, :].set(bc_y_high)

    # ── Interior mask ───────────────────────────────────────────────────────
    is_interior = jnp.ones(shape, dtype=bool)
    is_interior = is_interior.at[:, 0, :].set(False)
    is_interior = is_interior.at[:, -1, :].set(False)

    # ── RHS from BCs: rhs = -A(ρ̄_bc)|_interior = ∇·(D̄∇ρ̄_bc)|_interior ──
    rhs_full = diffusion_operator(rho_bc, D_bar, dx, dy, dz)
    rhs = jnp.where(is_interior, rhs_full, 0.0).ravel()

    # ── Interior-restricted operator A_ii (SPD) ─────────────────────────────
    def matvec(v_flat: Float[Array, "n"]) -> Float[Array, "n"]:
        v = v_flat.reshape(shape)
        v_ext = jnp.where(is_interior, v, 0.0)
        Av = -diffusion_operator(v_ext, D_bar, dx, dy, dz)
        return jnp.where(is_interior, Av, 0.0).ravel()

    # ── FFT Poisson preconditioner M⁻¹ ≈ (-∇²)⁻¹ ────────────────────────
    # Uses periodic FFT Poisson as an approximate preconditioner.
    # Removes grid-size-dependent condition number, leaving κ_eff ~ D̄_max/D̄_min.
    # The periodic approx is imperfect at y-boundaries but JITs instantly.
    from ionax.numerics.convolution import build_poisson_kernel, solve_poisson_fft
    poisson_kernel = build_poisson_kernel(nx, ny, nz, nx * dx, ny * dy, nz * dz)

    def precond(v_flat: Float[Array, "n"]) -> Float[Array, "n"]:
        v = v_flat.reshape(shape)
        v_int = jnp.where(is_interior, v, 0.0)
        u = solve_poisson_fft(v_int, poisson_kernel)
        return jnp.where(is_interior, u, 0.0).ravel()

    # ── Initial guess: interior part of (rho_bar_init - rho_bc) ────────────
    x0 = jnp.where(is_interior, rho_bar_init - rho_bc, 0.0).ravel()

    # ── CG solve ────────────────────────────────────────────────────────────
    M_precond = precond if use_preconditioner else None
    x_flat, info = jax.scipy.sparse.linalg.cg(
        matvec, rhs, x0=x0, maxiter=maxiter, tol=tol, M=M_precond,
    )
    if info is not None and info > 0:
        import warnings
        warnings.warn(
            f"solve_slotboom_cg: CG did not converge in {maxiter} iterations "
            f"(info={info}). Density update may be inaccurate. "
            "Consider increasing np_cg_maxiter or np_cg_tol.",
            RuntimeWarning,
            stacklevel=2,
        )

    # ── Reconstruct full solution ────────────────────────────────────────────
    x_int = jnp.where(is_interior, x_flat.reshape(shape), 0.0)
    return x_int + rho_bc


def solve_poisson_dirichlet_y_cg(
    rhs_field: Float[Array, "nx ny nz"],
    bc_y_low: Float[Array, "nx nz"],
    bc_y_high: Float[Array, "nx nz"],
    dx: float,
    dy: float,
    dz: float,
    maxiter: int = 400,
    tol: float = 1e-8,
) -> Float[Array, "nx ny nz"]:
    """
    Solve -∇²φ = rhs with Dirichlet BCs at y=0 and y=ny-1 via CG.

    Used when the FFT Poisson solver (periodic BCs) is not appropriate,
    e.g., for large applied voltages where φ ≠ const at boundaries.

    For the uniform-D case (D=1), this is equivalent to solve_slotboom_cg.
    """
    shape = rhs_field.shape
    D_uniform = jnp.ones(shape)

    # Build rhs incorporating BC values
    phi_bc = jnp.zeros(shape)
    phi_bc = phi_bc.at[:, 0, :].set(bc_y_low)
    phi_bc = phi_bc.at[:, -1, :].set(bc_y_high)

    is_interior = jnp.ones(shape, dtype=bool)
    is_interior = is_interior.at[:, 0, :].set(False)
    is_interior = is_interior.at[:, -1, :].set(False)

    # Modified rhs: rhs_int - (-∇² phi_bc)|_interior
    # = rhs + ∇·(D∇phi_bc)|_interior (with D=1)
    rhs_bc = diffusion_operator(phi_bc, D_uniform, dx, dy, dz)
    rhs_combined = jnp.where(is_interior, rhs_field + rhs_bc, 0.0).ravel()

    def matvec(v_flat):
        v = v_flat.reshape(shape)
        v_ext = jnp.where(is_interior, v, 0.0)
        Av = -diffusion_operator(v_ext, D_uniform, dx, dy, dz)
        return jnp.where(is_interior, Av, 0.0).ravel()

    x0 = jnp.zeros(shape).ravel()
    x_flat, info = jax.scipy.sparse.linalg.cg(
        matvec, rhs_combined, x0=x0, maxiter=maxiter, tol=tol
    )
    if info is not None and info > 0:
        import warnings
        warnings.warn(
            f"solve_poisson_dirichlet_y_cg: CG did not converge in {maxiter} iterations "
            f"(info={info}). Potential update may be inaccurate.",
            RuntimeWarning,
            stacklevel=2,
        )

    x_int = jnp.where(is_interior, x_flat.reshape(shape), 0.0)
    return x_int + phi_bc
