"""
Numerical methods for PNP-cDFT: FFT convolution, finite differences, quadrature.
All operations are JAX-compatible for GPU acceleration and JIT compilation.
"""

from typing import Tuple, Callable, Optional
from functools import partial

import jax
import jax.numpy as jnp
from jax import jit, vmap, lax
from jaxtyping import Array, Float, PyTree

from ionax.core.state import Grid


# ============================================================================
# FFT-based Convolution Operations
# ============================================================================

@jit
def convolve_fft(
    f: Float[Array, "nx ny nz"],
    g: Float[Array, "nx ny nz"],
    volume_element: float,
) -> Float[Array, "nx ny nz"]:
    """
    Compute 3D convolution using FFT: h(r) = ∫ f(r') g(r - r') dr'
    
    JIT-compiled for GPU acceleration.
    """
    f_fft = jnp.fft.fftn(f)
    g_fft = jnp.fft.fftn(g)
    h_fft = f_fft * g_fft * volume_element
    return jnp.real(jnp.fft.ifftn(h_fft))


@jit
def convolve_fft_with_kernel(
    f: Float[Array, "nx ny nz"],
    kernel_fft: Float[Array, "nx ny nz"],
) -> Float[Array, "nx ny nz"]:
    """Convolution with pre-computed kernel FFT."""
    f_fft = jnp.fft.fftn(f)
    return jnp.real(jnp.fft.ifftn(f_fft * kernel_fft))


@partial(jit, static_argnums=(2,))
def batch_convolve_fft(
    f_batch: Float[Array, "batch nx ny nz"],
    kernels_fft: Float[Array, "batch nx ny nz"],
    volume_element: float,
) -> Float[Array, "batch nx ny nz"]:
    """Batched convolution using vmap for multiple species."""
    def single_convolve(f, k):
        f_fft = jnp.fft.fftn(f)
        return jnp.real(jnp.fft.ifftn(f_fft * k)) * volume_element
    
    return vmap(single_convolve)(f_batch, kernels_fft)


# ============================================================================
# Spherical Shell Integration (Delta Function Handling)
# ============================================================================

@partial(jit, static_argnums=(4, 5))
def spherical_shell_integral_single(
    f: Float[Array, "nx ny nz"],
    center: Float[Array, "3"],
    radius: float,
    grid_params: Tuple[int, int, int, float, float, float, float, float, float],
    n_theta: int = 32,
    n_phi: int = 16,
) -> float:
    """
    Integrate function f over a spherical shell at given radius.
    
    Handles integrals with delta functions:
    I(r) = ∫ f(r') δ(|r' - r| - R) dr' = R² ∫ f(r + R n̂) dΩ
    
    Uses Lebedev quadrature for efficient spherical integration.
    """
    nx, ny, nz, lx, ly, lz, dx, dy, dz = grid_params
    cx, cy, cz = center
    
    # Generate quadrature points on unit sphere
    phi = jnp.linspace(0, jnp.pi, n_phi)
    theta = jnp.linspace(0, 2 * jnp.pi, n_theta, endpoint=False)
    
    THETA, PHI = jnp.meshgrid(theta, phi, indexing='ij')
    
    # Points on sphere surface
    x_pts = cx + radius * jnp.sin(PHI) * jnp.cos(THETA)
    y_pts = cy + radius * jnp.sin(PHI) * jnp.sin(THETA)
    z_pts = cz + radius * jnp.cos(PHI)
    
    # Periodic boundary conditions
    x_pts = x_pts % lx
    y_pts = y_pts % ly
    z_pts = z_pts % lz
    
    # Vectorized trilinear interpolation
    f_vals = _batch_trilinear_interpolate(
        f, x_pts.ravel(), y_pts.ravel(), z_pts.ravel(),
        nx, ny, nz, dx, dy, dz
    ).reshape(n_theta, n_phi)
    
    # Quadrature weights (trapezoidal rule)
    dphi = jnp.pi / (n_phi - 1)
    dtheta = 2 * jnp.pi / n_theta
    sin_phi = jnp.sin(PHI)
    
    # Integrate: R² ∫∫ f sin(φ) dθ dφ
    result = jnp.sum(f_vals * sin_phi) * dphi * dtheta * radius**2
    
    return result


@jit
def _batch_trilinear_interpolate(
    f: Float[Array, "nx ny nz"],
    x: Float[Array, "n"],
    y: Float[Array, "n"],
    z: Float[Array, "n"],
    nx: int,
    ny: int,
    nz: int,
    dx: float,
    dy: float,
    dz: float,
) -> Float[Array, "n"]:
    """Vectorized trilinear interpolation for batch of points."""
    # Grid indices
    ix = x / dx
    iy = y / dy
    iz = z / dz
    
    i0 = jnp.floor(ix).astype(jnp.int32) % nx
    j0 = jnp.floor(iy).astype(jnp.int32) % ny
    k0 = jnp.floor(iz).astype(jnp.int32) % nz
    
    i1 = (i0 + 1) % nx
    j1 = (j0 + 1) % ny
    k1 = (k0 + 1) % nz
    
    # Fractional positions
    xd = ix - jnp.floor(ix)
    yd = iy - jnp.floor(iy)
    zd = iz - jnp.floor(iz)
    
    # Get corner values
    c000 = f[i0, j0, k0]
    c100 = f[i1, j0, k0]
    c010 = f[i0, j1, k0]
    c110 = f[i1, j1, k0]
    c001 = f[i0, j0, k1]
    c101 = f[i1, j0, k1]
    c011 = f[i0, j1, k1]
    c111 = f[i1, j1, k1]
    
    # Trilinear interpolation
    c00 = c000 * (1 - xd) + c100 * xd
    c01 = c001 * (1 - xd) + c101 * xd
    c10 = c010 * (1 - xd) + c110 * xd
    c11 = c011 * (1 - xd) + c111 * xd
    
    c0 = c00 * (1 - yd) + c10 * yd
    c1 = c01 * (1 - yd) + c11 * yd
    
    return c0 * (1 - zd) + c1 * zd


# ============================================================================
# Finite Difference Operators
# ============================================================================

@jit
def laplacian_7pt(
    f: Float[Array, "nx ny nz"],
    dx: float,
    dy: float,
    dz: float,
) -> Float[Array, "nx ny nz"]:
    """
    7-point finite difference Laplacian with periodic boundaries.
    
    ∇²f ≈ (f_{i+1} - 2f_i + f_{i-1})/dx² + ... for each direction
    """
    # Roll operations for periodic boundaries
    lapl = (
        (jnp.roll(f, -1, axis=0) - 2*f + jnp.roll(f, 1, axis=0)) / dx**2
        + (jnp.roll(f, -1, axis=1) - 2*f + jnp.roll(f, 1, axis=1)) / dy**2
        + (jnp.roll(f, -1, axis=2) - 2*f + jnp.roll(f, 1, axis=2)) / dz**2
    )
    return lapl


@jit
def gradient_central(
    f: Float[Array, "nx ny nz"],
    dx: float,
    dy: float,
    dz: float,
) -> Tuple[Float[Array, "nx ny nz"], Float[Array, "nx ny nz"], Float[Array, "nx ny nz"]]:
    """Central difference gradient with periodic boundaries."""
    grad_x = (jnp.roll(f, -1, axis=0) - jnp.roll(f, 1, axis=0)) / (2 * dx)
    grad_y = (jnp.roll(f, -1, axis=1) - jnp.roll(f, 1, axis=1)) / (2 * dy)
    grad_z = (jnp.roll(f, -1, axis=2) - jnp.roll(f, 1, axis=2)) / (2 * dz)
    return grad_x, grad_y, grad_z


@jit
def divergence(
    fx: Float[Array, "nx ny nz"],
    fy: Float[Array, "nx ny nz"],
    fz: Float[Array, "nx ny nz"],
    dx: float,
    dy: float,
    dz: float,
) -> Float[Array, "nx ny nz"]:
    """Divergence of vector field with periodic boundaries."""
    div_x = (jnp.roll(fx, -1, axis=0) - jnp.roll(fx, 1, axis=0)) / (2 * dx)
    div_y = (jnp.roll(fy, -1, axis=1) - jnp.roll(fy, 1, axis=1)) / (2 * dy)
    div_z = (jnp.roll(fz, -1, axis=2) - jnp.roll(fz, 1, axis=2)) / (2 * dz)
    return div_x + div_y + div_z


@jit
def diffusion_operator(
    rho: Float[Array, "nx ny nz"],
    D: Float[Array, "nx ny nz"],
    dx: float,
    dy: float,
    dz: float,
) -> Float[Array, "nx ny nz"]:
    """
    Compute ∇·(D∇ρ) with spatially varying diffusion coefficient.
    Uses harmonic averaging at interfaces.
    """
    # Harmonic mean for interface diffusion coefficients
    def harmonic_mean(a, b):
        return 2 * a * b / (a + b + 1e-30)
    
    # Face-centered diffusion coefficients
    D_xp = harmonic_mean(D, jnp.roll(D, -1, axis=0))
    D_xm = harmonic_mean(D, jnp.roll(D, 1, axis=0))
    D_yp = harmonic_mean(D, jnp.roll(D, -1, axis=1))
    D_ym = harmonic_mean(D, jnp.roll(D, 1, axis=1))
    D_zp = harmonic_mean(D, jnp.roll(D, -1, axis=2))
    D_zm = harmonic_mean(D, jnp.roll(D, 1, axis=2))
    
    # Fluxes
    flux_x = (
        D_xp * (jnp.roll(rho, -1, axis=0) - rho)
        - D_xm * (rho - jnp.roll(rho, 1, axis=0))
    ) / dx**2
    
    flux_y = (
        D_yp * (jnp.roll(rho, -1, axis=1) - rho)
        - D_ym * (rho - jnp.roll(rho, 1, axis=1))
    ) / dy**2
    
    flux_z = (
        D_zp * (jnp.roll(rho, -1, axis=2) - rho)
        - D_zm * (rho - jnp.roll(rho, 1, axis=2))
    ) / dz**2
    
    return flux_x + flux_y + flux_z


# ============================================================================
# FFT-based Poisson Solver
# ============================================================================

def build_poisson_kernel(
    nx: int,
    ny: int, 
    nz: int,
    lx: float,
    ly: float,
    lz: float,
) -> Float[Array, "nx ny nz"]:
    """Build FFT kernel for Poisson equation: -∇²φ = ρ"""
    dx, dy, dz = lx/nx, ly/ny, lz/nz
    
    kx = 2 * jnp.pi * jnp.fft.fftfreq(nx, dx)
    ky = 2 * jnp.pi * jnp.fft.fftfreq(ny, dy)
    kz = 2 * jnp.pi * jnp.fft.fftfreq(nz, dz)
    
    KX, KY, KZ = jnp.meshgrid(kx, ky, kz, indexing='ij')
    k_sq = KX**2 + KY**2 + KZ**2
    
    # Avoid division by zero at k=0
    k_sq_safe = jnp.where(k_sq == 0, 1.0, k_sq)
    kernel = jnp.where(k_sq == 0, 0.0, 1.0 / k_sq_safe)
    
    return kernel


@jit
def solve_poisson_fft(
    rho: Float[Array, "nx ny nz"],
    poisson_kernel: Float[Array, "nx ny nz"],
) -> Float[Array, "nx ny nz"]:
    """Solve Poisson equation using FFT: -∇²φ = ρ"""
    rho_fft = jnp.fft.fftn(rho)
    phi_fft = rho_fft * poisson_kernel
    return jnp.real(jnp.fft.ifftn(phi_fft))


# ============================================================================
# Mixed-BC Poisson: FFT(x,z) + Tridiagonal(y) — Dirichlet in y
# ============================================================================

def solve_poisson_dirichlet_y(
    rho: Float[Array, "nx ny nz"],
    dx: float,
    dy: float,
    dz: float,
    phi_y_low: Float[Array, "nx nz"],
    phi_y_high: Float[Array, "nx nz"],
) -> Float[Array, "nx ny nz"]:
    """
    Solve  -∇²φ = ρ  with:
      - Periodic BCs in x and z
      - Dirichlet BCs in y: φ(:,0,:)=phi_y_low, φ(:,-1,:)=phi_y_high

    Method: 2D FFT in (x,z), then tridiagonal Thomas solve in y for each
    (kx,kz) mode. O(nx*nz*log(nx*nz)*ny) — fast and exact for these BCs.

    This replaces the incorrect approach of FFT(x,y,z) + boundary override,
    which assumes periodic BCs in y.
    """
    nx, ny, nz = rho.shape

    # 2D FFT in x and z (periodic directions)
    rho_hat = jnp.fft.fft2(rho, axes=(0, 2))            # (nx, ny, nz) complex
    bc_low_hat  = jnp.fft.fft2(phi_y_low,  axes=(0, 1)) # (nx, nz) complex
    bc_high_hat = jnp.fft.fft2(phi_y_high, axes=(0, 1)) # (nx, nz) complex

    # Wavenumbers in x and z
    kx = 2 * jnp.pi * jnp.fft.fftfreq(nx, dx)
    kz = 2 * jnp.pi * jnp.fft.fftfreq(nz, dz)
    KX, KZ = jnp.meshgrid(kx, kz, indexing='ij')        # (nx, nz)
    kxz_sq = KX**2 + KZ**2                               # (nx, nz)

    # For each (kx,kz) mode, the 1D equation in y is:
    #   -d²φ̂/dy² + (kx²+kz²)φ̂ = ρ̂   with Dirichlet BCs
    #
    # Discretised:  -(φ̂_{j-1} - 2φ̂_j + φ̂_{j+1})/dy² + λ²φ̂_j = ρ̂_j
    # → -φ̂_{j-1} + (2 + λ²dy²)φ̂_j - φ̂_{j+1} = ρ̂_j dy²
    #
    # Tridiagonal: a_j = -1, b_j = 2 + λ²dy², c_j = -1, d_j = ρ̂_j dy²
    # BCs: φ̂_0 = bc_low_hat, φ̂_{ny-1} = bc_high_hat

    dy2 = dy * dy
    lam2_dy2 = kxz_sq * dy2  # (nx, nz) — the kx²+kz² contribution per mode

    # Interior points: j = 1, ..., ny-2  (ny-2 unknowns)
    n_int = ny - 2

    # Build RHS: rho_hat[:, 1:-1, :] * dy²
    # Incorporate BCs: j=1 gets +bc_low, j=ny-2 gets +bc_high
    rhs = rho_hat[:, 1:-1, :] * dy2  # (nx, n_int, nz) complex
    rhs = rhs.at[:, 0, :].add(bc_low_hat)    # +φ̂_0 for j=1 (from -(-1)*φ̂_0)
    rhs = rhs.at[:, -1, :].add(bc_high_hat)  # +φ̂_{ny-1} for j=n_int-1

    # Diagonal: b = 2 + λ²dy², same for all interior j
    # Off-diagonals: a = c = -1 (constants)
    # b varies by (kx,kz) but is constant across j.

    # Thomas algorithm vectorised over (kx,kz) modes:
    # Since a=c=-1 and b is constant per mode, this is very efficient.
    def thomas_solve(rhs_mode, b_mode):
        """Solve tridiagonal [-1, b, -1] system of size n_int."""
        # Forward sweep
        def fwd_step(carry, d_j):
            c_prev, d_prev = carry  # c_prev = modified c, d_prev = modified d
            w = -1.0 / (b_mode + c_prev)  # a_j / (b_j - a_j * c_{j-1})... wait
            # Standard Thomas: for a=-1, b=b_mode, c=-1
            # c'_0 = c_0/b_0 = -1/b_mode
            # For j>0: c'_j = c_j / (b_j - a_j c'_{j-1}) = -1 / (b_mode - (-1)*c_prev)
            #        = -1 / (b_mode + c_prev)
            c_new = -1.0 / (b_mode + c_prev)
            # d'_j = (d_j - a_j d'_{j-1}) / (b_j - a_j c'_{j-1})
            #       = (d_j + d_prev) / (b_mode + c_prev)
            d_new = (d_j + d_prev) / (b_mode + c_prev)
            return (c_new, d_new), (c_new, d_new)

        # Initial values (j=0)
        c0 = -1.0 / b_mode
        d0 = rhs_mode[0] / b_mode
        _, fwd_out = jax.lax.scan(fwd_step, (c0, d0), rhs_mode[1:])
        c_all = jnp.concatenate([jnp.array([c0]), fwd_out[0]])
        d_all = jnp.concatenate([jnp.array([d0]), fwd_out[1]])

        # Backward substitution
        def bwd_step(x_next, j_data):
            c_j, d_j = j_data
            x_j = d_j - c_j * x_next
            return x_j, x_j

        x_last = d_all[-1]
        # Scan backwards over j = n_int-2, ..., 0
        _, x_rev = jax.lax.scan(
            bwd_step, x_last,
            (c_all[:-1][::-1], d_all[:-1][::-1])
        )
        x_sol = jnp.concatenate([x_rev[::-1], jnp.array([x_last])])
        return x_sol

    # Vectorise Thomas solve over all (kx,kz) modes
    # rhs: (nx, n_int, nz), b: (nx, nz) → want to solve for each (ix, iz)
    # Reshape to (nx*nz, n_int) then scan
    rhs_flat = rhs.transpose(0, 2, 1).reshape(nx * nz, n_int)   # (nx*nz, n_int)
    b_flat = (2.0 + lam2_dy2).ravel()                            # (nx*nz,)

    # vmap over the (kx,kz) index
    phi_int_flat = jax.vmap(thomas_solve)(rhs_flat, b_flat)  # (nx*nz, n_int)
    phi_int = phi_int_flat.reshape(nx, nz, n_int).transpose(0, 2, 1)  # (nx, n_int, nz)

    # Assemble full solution: [bc_low, interior, bc_high]
    phi_hat = jnp.concatenate([
        bc_low_hat[:, None, :],   # (nx, 1, nz)
        phi_int,                  # (nx, n_int, nz)
        bc_high_hat[:, None, :],  # (nx, 1, nz)
    ], axis=1)  # (nx, ny, nz)

    # Inverse 2D FFT in x and z
    phi = jnp.real(jnp.fft.ifft2(phi_hat, axes=(0, 2)))
    return phi


def solve_debye_huckel_dirichlet_y(
    rho: Float[Array, "nx ny nz"],
    dx: float,
    dy: float,
    dz: float,
    kappa_sq: float,
    phi_y_low: Float[Array, "nx nz"],
    phi_y_high: Float[Array, "nx nz"],
) -> Float[Array, "nx ny nz"]:
    """
    Solve the linearized Poisson-Boltzmann (Debye-Hückel) equation:
        -∇²φ + κ²φ = ρ
    with Dirichlet BCs in y and periodic in x,z.

    Same as solve_poisson_dirichlet_y but with the Debye screening term κ²φ
    on the LHS, which shifts the tridiagonal diagonal by κ²dy².
    """
    nx, ny, nz = rho.shape

    rho_hat = jnp.fft.fft2(rho, axes=(0, 2))
    bc_low_hat  = jnp.fft.fft2(phi_y_low,  axes=(0, 1))
    bc_high_hat = jnp.fft.fft2(phi_y_high, axes=(0, 1))

    kx = 2 * jnp.pi * jnp.fft.fftfreq(nx, dx)
    kz = 2 * jnp.pi * jnp.fft.fftfreq(nz, dz)
    KX, KZ = jnp.meshgrid(kx, kz, indexing='ij')
    kxz_sq = KX**2 + KZ**2

    dy2 = dy * dy
    # The extra kappa_sq shifts the diagonal: b = 2 + (kx²+kz²+κ²)dy²
    lam2_dy2 = (kxz_sq + kappa_sq) * dy2

    n_int = ny - 2
    rhs = rho_hat[:, 1:-1, :] * dy2
    rhs = rhs.at[:, 0, :].add(bc_low_hat)
    rhs = rhs.at[:, -1, :].add(bc_high_hat)

    def thomas_solve(rhs_mode, b_mode):
        def fwd_step(carry, d_j):
            c_prev, d_prev = carry
            c_new = -1.0 / (b_mode + c_prev)
            d_new = (d_j + d_prev) / (b_mode + c_prev)
            return (c_new, d_new), (c_new, d_new)

        c0 = -1.0 / b_mode
        d0 = rhs_mode[0] / b_mode
        _, fwd_out = jax.lax.scan(fwd_step, (c0, d0), rhs_mode[1:])
        c_all = jnp.concatenate([jnp.array([c0]), fwd_out[0]])
        d_all = jnp.concatenate([jnp.array([d0]), fwd_out[1]])

        def bwd_step(x_next, j_data):
            c_j, d_j = j_data
            x_j = d_j - c_j * x_next
            return x_j, x_j

        x_last = d_all[-1]
        _, x_rev = jax.lax.scan(
            bwd_step, x_last,
            (c_all[:-1][::-1], d_all[:-1][::-1])
        )
        x_sol = jnp.concatenate([x_rev[::-1], jnp.array([x_last])])
        return x_sol

    rhs_flat = rhs.transpose(0, 2, 1).reshape(nx * nz, n_int)
    b_flat = (2.0 + lam2_dy2).ravel()

    phi_int_flat = jax.vmap(thomas_solve)(rhs_flat, b_flat)
    phi_int = phi_int_flat.reshape(nx, nz, n_int).transpose(0, 2, 1)

    phi_hat = jnp.concatenate([
        bc_low_hat[:, None, :],
        phi_int,
        bc_high_hat[:, None, :],
    ], axis=1)

    phi = jnp.real(jnp.fft.ifft2(phi_hat, axes=(0, 2)))
    return phi


# ============================================================================
# Slotboom Transformation Utilities
# ============================================================================

@jit
def slotboom_transform(
    rho: Float[Array, "nx ny nz"],
    phi: Float[Array, "nx ny nz"],
    mu_ex: Float[Array, "nx ny nz"],
    valence: int,
) -> Float[Array, "nx ny nz"]:
    """
    Apply Slotboom transformation: ρ̄ = ρ exp(q·φ* + μ_ex/kT)

    phi and mu_ex must both be in dimensionless kT units:
      phi  = eφ/(kT)  (reduced potential, output of the FFT Poisson solver)
      mu_ex = μ^ex / kT  (FMT + MSA + short-range, all in kT)
    """
    exponent = jnp.clip(valence * phi + mu_ex, -50.0, 50.0)
    return rho * jnp.exp(exponent)


@jit
def inverse_slotboom(
    rho_bar: Float[Array, "nx ny nz"],
    phi: Float[Array, "nx ny nz"],
    mu_ex: Float[Array, "nx ny nz"],
    valence: int,
) -> Float[Array, "nx ny nz"]:
    """Inverse Slotboom: ρ = ρ̄ exp(-(q·φ* + μ_ex/kT))"""
    exponent = jnp.clip(-(valence * phi + mu_ex), -50.0, 50.0)
    return rho_bar * jnp.exp(exponent)


@jit
def slotboom_diffusion_coeff(
    D: float,
    phi: Float[Array, "nx ny nz"],
    mu_ex: Float[Array, "nx ny nz"],
    valence: int,
) -> Float[Array, "nx ny nz"]:
    """
    Transformed diffusion coefficient: D̄ = D exp(-(q·φ* + μ_ex/kT))
    """
    exponent = jnp.clip(-(valence * phi + mu_ex), -50.0, 50.0)
    return D * jnp.exp(exponent)




# ============================================================================
# PyTree-compatible State Operations
# ============================================================================

def tree_add(tree1: PyTree, tree2: PyTree) -> PyTree:
    """Add two PyTrees element-wise."""
    return jax.tree_util.tree_map(lambda a, b: a + b, tree1, tree2)


def tree_scale(tree: PyTree, scalar: float) -> PyTree:
    """Scale PyTree by scalar."""
    return jax.tree_util.tree_map(lambda x: x * scalar, tree)


def tree_norm(tree: PyTree) -> float:
    """Compute L2 norm of PyTree."""
    leaves = jax.tree_util.tree_leaves(tree)
    return jnp.sqrt(sum(jnp.sum(x**2) for x in leaves))


def tree_max_abs(tree: PyTree) -> float:
    """Compute maximum absolute value in PyTree."""
    leaves = jax.tree_util.tree_leaves(tree)
    return max(jnp.max(jnp.abs(x)) for x in leaves)


@jit
def relaxation_update(
    new_val: Float[Array, "..."],
    old_val: Float[Array, "..."],
    lambda_relax: float,
) -> Float[Array, "..."]:
    """Apply relaxation: x_new = λ * x_new + (1-λ) * x_old"""
    return lambda_relax * new_val + (1.0 - lambda_relax) * old_val
