"""Warp kernels for ionax's hot paths.

Provides:
  - ``phi_esfmt_kernel`` — fused element-wise evaluation of the esFMT
    free-energy density Φ(n0..T3, A, B).  Replaces ~20 JAX element-wise ops
    (jnp.log, jnp.where, multiply) with a single GPU kernel, removing
    intermediate allocations and giving measurable speedup on CUDA.

  - ``fused_phi_esfmt`` — JAX-callable wrapper.  On CUDA dispatches through
    ``warp.jax_kernel(enable_backward=True)``, which auto-generates the kernel
    adjoint so ``jax.grad`` / ``jax.value_and_grad`` flow through without a
    "FFI call cannot be differentiated" error.  CPU falls back to direct
    ``wp.launch`` + numpy roundtrip for correctness validation only.

  - ``fused_sg_operator`` — JAX-callable Scharfetter-Gummel NP operator
    Aρ = −∇·F, F_{j+1/2} = D/h [B(−ΔV) ρ_{j+1} − B(ΔV) ρ_j].
    Fuses Bernoulli evaluation + 6-face stencil into one GPU pass, avoiding
    the 12 intermediate arrays produced by the jnp.roll-based JAX path.
    Periodic BCs in x and z; periodic-wrap in y (caller masks Dirichlet BCs).

The esFMT kernel matches ``esFMTFunctional.free_energy_density`` to ~1e-5 (float32).
The SG kernel matches ``_sg_operator`` to ~1e-12 (float64).
"""

from ionax.warp_backend import WARP_AVAILABLE

_PHI_KERNEL = None       # cached @wp.kernel
_PHI_JAX_KERNEL = None   # cached jax_kernel wrapper (GPU, autodiff-enabled)


def _build_phi_kernel():
    """Define and cache the Warp forward kernel + JAX wrapper.

    Returns
    -------
    (warp_kernel, jax_kernel_wrapper_or_None)
        Raw Warp kernel always; JAX wrapper only when a CUDA device is present
        (``warp.jax_kernel`` requires GPU).  Built with ``enable_backward=True``
        so Warp auto-generates the adjoint and ``jax.grad`` flows through.
    """
    global _PHI_KERNEL, _PHI_JAX_KERNEL
    if _PHI_KERNEL is not None:
        return _PHI_KERNEL, _PHI_JAX_KERNEL
    if not WARP_AVAILABLE:
        return None, None

    import warp as wp

    @wp.kernel
    def phi_esfmt_kernel(
        n0: wp.array(dtype=wp.float32),
        n1: wp.array(dtype=wp.float32),
        n2: wp.array(dtype=wp.float32),
        n3: wp.array(dtype=wp.float32),   # = η
        nv1_dot_nv2: wp.array(dtype=wp.float32),
        nv2_sq: wp.array(dtype=wp.float32),
        nvTnv: wp.array(dtype=wp.float32),
        T2: wp.array(dtype=wp.float32),
        T3: wp.array(dtype=wp.float32),
        A: wp.array(dtype=wp.float32),
        B: wp.array(dtype=wp.float32),
        phi: wp.array(dtype=wp.float32),
    ):
        tid = wp.tid()
        eta = wp.clamp(n3[tid], 1.0e-12, 1.0 - 1.0e-8)
        one_m_eta = 1.0 - eta

        # Φ₁ = −n0 ln(1−η)
        Phi1 = -n0[tid] * wp.log(one_m_eta)

        # Φ₂ = (n1 n2 − nv1·nv2) / (1−η)
        Phi2 = (n1[tid] * n2[tid] - nv1_dot_nv2[tid]) / one_m_eta

        # Φ₃_A = n2³ − 3 n2 |nv2|² + 3 nv2·T·nv2 − Tr(T³)
        # Φ₃_B = n2³ − 3 n2 Tr(T²) + 2 Tr(T³)
        # Φ₃   = (A Φ₃_A + B Φ₃_B) / (24π (1−η)²)
        n2_cube = n2[tid] * n2[tid] * n2[tid]
        term_A = n2_cube - 3.0 * n2[tid] * nv2_sq[tid] + 3.0 * nvTnv[tid] - T3[tid]
        term_B = n2_cube - 3.0 * n2[tid] * T2[tid] + 2.0 * T3[tid]
        denom = 24.0 * 3.14159265358979323846 * one_m_eta * one_m_eta
        Phi3 = (A[tid] * term_A + B[tid] * term_B) / denom

        unsat = Phi1 + Phi2 + Phi3
        phi[tid] = wp.where(n3[tid] >= 0.999, 1.0e10, unsat)

    _PHI_KERNEL = phi_esfmt_kernel
    has_cuda = any(d.alias.startswith("cuda") for d in wp.get_devices())
    if has_cuda:
        from warp import jax_kernel
        _PHI_JAX_KERNEL = jax_kernel(phi_esfmt_kernel, num_outputs=1, enable_backward=True)
    return _PHI_KERNEL, _PHI_JAX_KERNEL


def fused_phi_esfmt(n0, n1, n2, n3, nv1_dot_nv2, nv2_sq, nvTnv, T2, T3, A, B):
    """Evaluate esFMT Φ via a single fused Warp kernel.

    All inputs must be ``jax.Array`` of identical shape. ``A`` and ``B`` must
    be broadcast to that shape upstream.

    On CUDA: dispatches via ``warp.jax_kernel(enable_backward=True)`` —
    ``jax.grad`` flows through.  On CPU: direct ``wp.launch`` + numpy roundtrip
    for correctness validation only (non-differentiable).

    Raises
    ------
    RuntimeError
        If warp-lang is not installed.
    """
    import jax.numpy as jnp
    import numpy as np

    if not WARP_AVAILABLE:
        raise RuntimeError("warp-lang not installed; use the JAX path instead.")

    import warp as wp

    wk, jk = _build_phi_kernel()
    shape = n0.shape
    flat_inputs = [
        jnp.asarray(arr, dtype=jnp.float32).reshape(-1)
        for arr in (n0, n1, n2, n3, nv1_dot_nv2, nv2_sq, nvTnv, T2, T3, A, B)
    ]

    # CUDA path: autodiff-enabled via jax_kernel
    if jk is not None:
        phi_flat = jk(*flat_inputs)[0]
        return phi_flat.reshape(shape)

    # CPU fallback: correctness validation only (not differentiable)
    n = flat_inputs[0].size
    wp_inputs = [wp.array(np.asarray(arr), dtype=wp.float32, device="cpu") for arr in flat_inputs]
    wp_out = wp.zeros(n, dtype=wp.float32, device="cpu")
    wp.launch(wk, dim=n, inputs=wp_inputs, outputs=[wp_out], device="cpu")
    phi_flat = jnp.asarray(wp_out.numpy())
    return phi_flat.reshape(shape)


# ============================================================================
# Scharfetter-Gummel operator kernel
# ============================================================================

_SG_KERNEL     = None   # cached @wp.kernel
_SG_JAX_KERNEL = None   # cached jax_kernel wrapper (GPU, autodiff-enabled)


def _build_sg_kernel():
    """Define and cache the Warp SG-operator kernel + JAX wrapper."""
    global _SG_KERNEL, _SG_JAX_KERNEL
    if _SG_KERNEL is not None:
        return _SG_KERNEL, _SG_JAX_KERNEL
    if not WARP_AVAILABLE:
        return None, None

    import warp as wp

    @wp.kernel
    def sg_operator_kernel(
        rho:    wp.array(dtype=wp.float64),
        V:      wp.array(dtype=wp.float64),
        D:      wp.float64,
        dx:     wp.float64,
        dy:     wp.float64,
        dz:     wp.float64,
        nx:     int,
        ny:     int,
        nz:     int,
        A_rho:  wp.array(dtype=wp.float64),
    ):
        """
        Scharfetter-Gummel operator for one grid point tid = i*ny*nz + j*nz + k.

        Computes A_rho[tid] = -div F evaluated at (i,j,k) where
            F_{j+1/2} = D/h * [B(-ΔV) * rho_{j+1}  -  B(ΔV) * rho_j]
            B(x) = x / (exp(x) - 1)

        Periodic wrapping in all three directions — Dirichlet BCs (y boundaries)
        are enforced by the caller via an interior mask.
        """
        tid = wp.tid()
        nyz = ny * nz

        # Decode flat index
        i  = tid / nyz
        jk = tid - i * nyz
        j  = jk / nz
        k  = jk - j * nz

        # Periodic neighbors
        i_p = (i + 1) % nx
        i_m = (i - 1 + nx) % nx
        j_p = (j + 1) % ny
        j_m = (j - 1 + ny) % ny
        k_p = (k + 1) % nz
        k_m = (k - 1 + nz) % nz

        # Flat neighbor indices
        c  = i   * nyz + j   * nz + k
        xp = i_p * nyz + j   * nz + k
        xm = i_m * nyz + j   * nz + k
        yp = i   * nyz + j_p * nz + k
        ym = i   * nyz + j_m * nz + k
        zp = i   * nyz + j   * nz + k_p
        zm = i   * nyz + j   * nz + k_m

        rho_c = rho[c]
        V_c   = V[c]

        # Bernoulli B(x) = x / (exp(x) - 1), evaluated in three regimes:
        #   |x| < 1e-4: Taylor  1 - x/2 + x²/12
        #   x  > 500:   → 0   (x·e^{-x})
        #   x  < -500:  → -x
        #   else:        x / expm1(x)

        # ── x direction ──────────────────────────────────────────────
        dV_xp = V[xp] - V_c        # ΔV for right face
        dV_xm = V_c   - V[xm]      # ΔV for left face

        # B(dV_xp) and B(-dV_xp)
        abs_xp = wp.abs(dV_xp)
        if abs_xp < wp.float64(1.0e-4):
            B_xp  = wp.float64(1.0) - dV_xp * wp.float64(0.5) + dV_xp * dV_xp * wp.float64(1.0/12.0)
            Bm_xp = wp.float64(1.0) + dV_xp * wp.float64(0.5) + dV_xp * dV_xp * wp.float64(1.0/12.0)
        elif dV_xp > wp.float64(500.0):
            B_xp  = wp.float64(0.0)
            Bm_xp = -dV_xp
        elif dV_xp < wp.float64(-500.0):
            B_xp  = -dV_xp
            Bm_xp = wp.float64(0.0)
        else:
            e1 = wp.exp(dV_xp) - wp.float64(1.0)
            B_xp  = dV_xp  / e1
            Bm_xp = -dV_xp / e1 + dV_xp   # B(-x) = B(x) + x

        abs_xm = wp.abs(dV_xm)
        if abs_xm < wp.float64(1.0e-4):
            B_xm  = wp.float64(1.0) - dV_xm * wp.float64(0.5) + dV_xm * dV_xm * wp.float64(1.0/12.0)
            Bm_xm = wp.float64(1.0) + dV_xm * wp.float64(0.5) + dV_xm * dV_xm * wp.float64(1.0/12.0)
        elif dV_xm > wp.float64(500.0):
            B_xm  = wp.float64(0.0)
            Bm_xm = -dV_xm
        elif dV_xm < wp.float64(-500.0):
            B_xm  = -dV_xm
            Bm_xm = wp.float64(0.0)
        else:
            e2 = wp.exp(dV_xm) - wp.float64(1.0)
            B_xm  = dV_xm  / e2
            Bm_xm = -dV_xm / e2 + dV_xm

        F_xp = (D / dx) * (Bm_xp * rho[xp] - B_xp * rho_c)
        F_xm = (D / dx) * (Bm_xm * rho_c   - B_xm * rho[xm])
        contrib_x = -(F_xp - F_xm) / dx

        # ── y direction ──────────────────────────────────────────────
        dV_yp = V[yp] - V_c
        dV_ym = V_c   - V[ym]

        abs_yp = wp.abs(dV_yp)
        if abs_yp < wp.float64(1.0e-4):
            B_yp  = wp.float64(1.0) - dV_yp * wp.float64(0.5) + dV_yp * dV_yp * wp.float64(1.0/12.0)
            Bm_yp = wp.float64(1.0) + dV_yp * wp.float64(0.5) + dV_yp * dV_yp * wp.float64(1.0/12.0)
        elif dV_yp > wp.float64(500.0):
            B_yp  = wp.float64(0.0)
            Bm_yp = -dV_yp
        elif dV_yp < wp.float64(-500.0):
            B_yp  = -dV_yp
            Bm_yp = wp.float64(0.0)
        else:
            e3 = wp.exp(dV_yp) - wp.float64(1.0)
            B_yp  = dV_yp  / e3
            Bm_yp = -dV_yp / e3 + dV_yp

        abs_ym = wp.abs(dV_ym)
        if abs_ym < wp.float64(1.0e-4):
            B_ym  = wp.float64(1.0) - dV_ym * wp.float64(0.5) + dV_ym * dV_ym * wp.float64(1.0/12.0)
            Bm_ym = wp.float64(1.0) + dV_ym * wp.float64(0.5) + dV_ym * dV_ym * wp.float64(1.0/12.0)
        elif dV_ym > wp.float64(500.0):
            B_ym  = wp.float64(0.0)
            Bm_ym = -dV_ym
        elif dV_ym < wp.float64(-500.0):
            B_ym  = -dV_ym
            Bm_ym = wp.float64(0.0)
        else:
            e4 = wp.exp(dV_ym) - wp.float64(1.0)
            B_ym  = dV_ym  / e4
            Bm_ym = -dV_ym / e4 + dV_ym

        F_yp = (D / dy) * (Bm_yp * rho[yp] - B_yp * rho_c)
        F_ym = (D / dy) * (Bm_ym * rho_c   - B_ym * rho[ym])
        contrib_y = -(F_yp - F_ym) / dy

        # ── z direction ──────────────────────────────────────────────
        dV_zp = V[zp] - V_c
        dV_zm = V_c   - V[zm]

        abs_zp = wp.abs(dV_zp)
        if abs_zp < wp.float64(1.0e-4):
            B_zp  = wp.float64(1.0) - dV_zp * wp.float64(0.5) + dV_zp * dV_zp * wp.float64(1.0/12.0)
            Bm_zp = wp.float64(1.0) + dV_zp * wp.float64(0.5) + dV_zp * dV_zp * wp.float64(1.0/12.0)
        elif dV_zp > wp.float64(500.0):
            B_zp  = wp.float64(0.0)
            Bm_zp = -dV_zp
        elif dV_zp < wp.float64(-500.0):
            B_zp  = -dV_zp
            Bm_zp = wp.float64(0.0)
        else:
            e5 = wp.exp(dV_zp) - wp.float64(1.0)
            B_zp  = dV_zp  / e5
            Bm_zp = -dV_zp / e5 + dV_zp

        abs_zm = wp.abs(dV_zm)
        if abs_zm < wp.float64(1.0e-4):
            B_zm  = wp.float64(1.0) - dV_zm * wp.float64(0.5) + dV_zm * dV_zm * wp.float64(1.0/12.0)
            Bm_zm = wp.float64(1.0) + dV_zm * wp.float64(0.5) + dV_zm * dV_zm * wp.float64(1.0/12.0)
        elif dV_zm > wp.float64(500.0):
            B_zm  = wp.float64(0.0)
            Bm_zm = -dV_zm
        elif dV_zm < wp.float64(-500.0):
            B_zm  = -dV_zm
            Bm_zm = wp.float64(0.0)
        else:
            e6 = wp.exp(dV_zm) - wp.float64(1.0)
            B_zm  = dV_zm  / e6
            Bm_zm = -dV_zm / e6 + dV_zm

        F_zp = (D / dz) * (Bm_zp * rho[zp] - B_zp * rho_c)
        F_zm = (D / dz) * (Bm_zm * rho_c   - B_zm * rho[zm])
        contrib_z = -(F_zp - F_zm) / dz

        A_rho[c] = contrib_x + contrib_y + contrib_z

    _SG_KERNEL = sg_operator_kernel
    has_cuda = any(d.alias.startswith("cuda") for d in wp.get_devices())
    if has_cuda:
        from warp import jax_kernel
        _SG_JAX_KERNEL = jax_kernel(sg_operator_kernel, num_outputs=1, enable_backward=True)
    return _SG_KERNEL, _SG_JAX_KERNEL


def fused_sg_operator(rho, V, D: float, dx: float, dy: float, dz: float):
    """Scharfetter-Gummel operator  Aρ = −∇·F  via a fused Warp kernel.

    Matches ``ionax.numerics.linear_solvers._sg_operator`` to ~1e-12 (float64).
    On CUDA: dispatches via ``warp.jax_kernel(enable_backward=True)`` so
    ``jax.grad`` flows through.  CPU falls back to ``wp.launch`` + numpy
    roundtrip (non-differentiable, for correctness validation only).

    Periodic BCs in all three directions — Dirichlet BCs at y-boundaries are
    enforced by the caller via an interior mask (same contract as JAX version).

    Parameters
    ----------
    rho, V : jax.Array, shape (nx, ny, nz), dtype float64
        Density and electrochemical driving potential.
    D : float
        Diffusion coefficient (cm²/s).
    dx, dy, dz : float
        Grid spacings (nm).

    Returns
    -------
    jax.Array, shape (nx, ny, nz)
        A·ρ  (same shape as input).
    """
    import jax.numpy as jnp
    import numpy as np

    if not WARP_AVAILABLE:
        raise RuntimeError("warp-lang not installed; use the JAX _sg_operator instead.")

    import warp as wp

    wk, jk = _build_sg_kernel()
    shape = rho.shape
    nx, ny, nz = shape
    n = nx * ny * nz

    rho_flat = jnp.asarray(rho, dtype=jnp.float64).reshape(-1)
    V_flat   = jnp.asarray(V,   dtype=jnp.float64).reshape(-1)

    if jk is not None:
        # CUDA path: autodiff-enabled
        A_rho_flat = jk(rho_flat, V_flat, D, dx, dy, dz, nx, ny, nz)[0]
        return A_rho_flat.reshape(shape)

    # CPU fallback: correctness validation only
    wp_rho   = wp.array(np.asarray(rho_flat), dtype=wp.float64, device="cpu")
    wp_V     = wp.array(np.asarray(V_flat),   dtype=wp.float64, device="cpu")
    wp_A_rho = wp.zeros(n, dtype=wp.float64, device="cpu")
    wp.launch(
        wk, dim=n,
        inputs=[wp_rho, wp_V, wp.float64(D), wp.float64(dx), wp.float64(dy), wp.float64(dz), int(nx), int(ny), int(nz)],
        outputs=[wp_A_rho],
        device="cpu",
    )
    return jnp.asarray(wp_A_rho.numpy()).reshape(shape)


# ============================================================================
# Slotboom transform kernel
# ============================================================================

_SLOTBOOM_KERNEL     = None
_SLOTBOOM_JAX_KERNEL = None


def _build_slotboom_kernel():
    """Build (and cache) the fused Slotboom-transform Warp kernel."""
    global _SLOTBOOM_KERNEL, _SLOTBOOM_JAX_KERNEL
    if _SLOTBOOM_KERNEL is not None:
        return _SLOTBOOM_KERNEL, _SLOTBOOM_JAX_KERNEL
    if not WARP_AVAILABLE:
        return None, None

    import warp as wp

    @wp.kernel
    def slotboom_transform_kernel(
        rho:    wp.array(dtype=wp.float64),  # (N,) density field
        V:      wp.array(dtype=wp.float64),  # (N,) V = z*phi + mu_ex (kT units)
        rho_bar: wp.array(dtype=wp.float64), # (N,) OUTPUT: rho * exp(V), clamped
        rho_max: wp.float64,                 # upper clamp (e.g. 1e6 * rho_bulk)
    ):
        """Fused Slotboom transform: rho_bar = clamp(rho * exp(V), 0, rho_max).

        Fuses exp + multiply + clamp into one GPU pass, avoiding two intermediate
        (N,) arrays that would otherwise live on-device between Gummel steps.
        The clamp prevents NaN blowup when V is large near grain-boundary sites.
        """
        tid = wp.tid()
        v = V[tid]
        # Guard: exp(v) for large v overflows float64 only above ~709.
        # Clamp V before exponentiation to avoid inf.
        v_clamped = wp.clamp(v, wp.float64(-500.0), wp.float64(500.0))
        val = rho[tid] * wp.exp(v_clamped)
        rho_bar[tid] = wp.clamp(val, wp.float64(0.0), rho_max)

    _SLOTBOOM_KERNEL = slotboom_transform_kernel
    has_cuda = any(d.alias.startswith("cuda") for d in wp.get_devices())
    if has_cuda:
        from warp import jax_kernel
        _SLOTBOOM_JAX_KERNEL = jax_kernel(
            slotboom_transform_kernel, num_outputs=1, enable_backward=True
        )
    return _SLOTBOOM_KERNEL, _SLOTBOOM_JAX_KERNEL


def fused_slotboom_transform(rho, V, rho_max: float = 1e10):
    """Fused Slotboom transform: ρ̄ = clamp(ρ × exp(V), 0, rho_max).

    Replaces the two-step ``jnp.exp(V)`` + ``rho * ...`` + ``jnp.clip(...)``
    sequence with a single GPU kernel pass.

    Parameters
    ----------
    rho : jax.Array, shape (nx, ny, nz), dtype float64
        Ion density in simulation units (nm⁻³).
    V : jax.Array, same shape
        Electrochemical driving potential V = z×φ + μ_ex in dimensionless kT units.
    rho_max : float
        Upper clamp on ρ̄ to prevent NaN propagation near high-V sites.

    Returns
    -------
    jax.Array, same shape — Slotboom-transformed density ρ̄.
    """
    import jax.numpy as jnp
    import numpy as np

    if not WARP_AVAILABLE:
        raise RuntimeError("warp-lang not installed; use jnp.exp directly.")

    import warp as wp

    wk, jk = _build_slotboom_kernel()
    shape = rho.shape
    n = rho.size

    rho_flat = jnp.asarray(rho, dtype=jnp.float64).reshape(-1)
    V_flat   = jnp.asarray(V,   dtype=jnp.float64).reshape(-1)

    if jk is not None:
        (out_flat,) = jk(rho_flat, V_flat, float(rho_max))
        return out_flat.reshape(shape)

    # CPU fallback
    wp_rho  = wp.array(np.asarray(rho_flat), dtype=wp.float64, device="cpu")
    wp_V    = wp.array(np.asarray(V_flat),   dtype=wp.float64, device="cpu")
    wp_out  = wp.zeros(n, dtype=wp.float64, device="cpu")
    wp.launch(wk, dim=n,
              inputs=[wp_rho, wp_V, wp.float64(rho_max)],
              outputs=[wp_out],
              device="cpu")
    return jnp.asarray(wp_out.numpy()).reshape(shape)


# ============================================================================
# Boundary-flux kernel (for conductivity)
# ============================================================================

_BFLUX_KERNEL     = None
_BFLUX_JAX_KERNEL = None


def _build_boundary_flux_kernel():
    """Build (and cache) the y-boundary Scharfetter-Gummel flux kernel."""
    global _BFLUX_KERNEL, _BFLUX_JAX_KERNEL
    if _BFLUX_KERNEL is not None:
        return _BFLUX_KERNEL, _BFLUX_JAX_KERNEL
    if not WARP_AVAILABLE:
        return None, None

    import warp as wp

    @wp.kernel
    def boundary_flux_y_kernel(
        rho_bar: wp.array(dtype=wp.float64),   # (nx*ny*nz,) Slotboom density
        V:       wp.array(dtype=wp.float64),   # (nx*ny*nz,) electrochemical potential
        D_bar:   wp.float64,                   # D_bar = D * rho_eq / rho_bulk (scalar)
        dy:      wp.float64,                   # grid spacing in y (nm)
        nx:      int,
        ny:      int,
        nz:      int,
        J_low:   wp.array(dtype=wp.float64),   # (nx*nz,) flux at j=0 face OUTPUT
        J_high:  wp.array(dtype=wp.float64),   # (nx*nz,) flux at j=ny-1 face OUTPUT
    ):
        """Compute y-directed SG flux at the two y-boundary faces only.

        Each thread handles one (i, k) column; reads j=0,1 and j=ny-2,ny-1.
        Output is J_y = (D_bar/dy) * [B(-ΔV)*rho_bar_{j+1} - B(ΔV)*rho_bar_j]
        at the low and high y-faces, which is what the conductivity integral needs.
        """
        tid = wp.tid()
        i = tid / nz
        k = tid - i * nz

        # Low y-face: flux between j=0 and j=1
        c0  = i * ny * nz + 0  * nz + k
        c1  = i * ny * nz + 1  * nz + k
        dV_low = V[c1] - V[c0]
        abs_low = wp.abs(dV_low)
        if abs_low < wp.float64(1.0e-4):
            B_low  = wp.float64(1.0) - dV_low * wp.float64(0.5) + dV_low * dV_low * wp.float64(1.0/12.0)
            Bm_low = wp.float64(1.0) + dV_low * wp.float64(0.5) + dV_low * dV_low * wp.float64(1.0/12.0)
        elif dV_low > wp.float64(500.0):
            B_low  = wp.float64(0.0)
            Bm_low = -dV_low
        elif dV_low < wp.float64(-500.0):
            B_low  = -dV_low
            Bm_low = wp.float64(0.0)
        else:
            e_low = wp.exp(dV_low) - wp.float64(1.0)
            B_low  = dV_low  / e_low
            Bm_low = -dV_low / e_low + dV_low
        J_low[tid] = (D_bar / dy) * (Bm_low * rho_bar[c1] - B_low * rho_bar[c0])

        # High y-face: flux between j=ny-2 and j=ny-1
        c_hi1 = i * ny * nz + (ny - 1) * nz + k
        c_hi0 = i * ny * nz + (ny - 2) * nz + k
        dV_hi = V[c_hi1] - V[c_hi0]
        abs_hi = wp.abs(dV_hi)
        if abs_hi < wp.float64(1.0e-4):
            B_hi  = wp.float64(1.0) - dV_hi * wp.float64(0.5) + dV_hi * dV_hi * wp.float64(1.0/12.0)
            Bm_hi = wp.float64(1.0) + dV_hi * wp.float64(0.5) + dV_hi * dV_hi * wp.float64(1.0/12.0)
        elif dV_hi > wp.float64(500.0):
            B_hi  = wp.float64(0.0)
            Bm_hi = -dV_hi
        elif dV_hi < wp.float64(-500.0):
            B_hi  = -dV_hi
            Bm_hi = wp.float64(0.0)
        else:
            e_hi = wp.exp(dV_hi) - wp.float64(1.0)
            B_hi  = dV_hi  / e_hi
            Bm_hi = -dV_hi / e_hi + dV_hi
        J_high[tid] = (D_bar / dy) * (Bm_hi * rho_bar[c_hi1] - B_hi * rho_bar[c_hi0])

    _BFLUX_KERNEL = boundary_flux_y_kernel
    has_cuda = any(d.alias.startswith("cuda") for d in wp.get_devices())
    if has_cuda:
        from warp import jax_kernel
        _BFLUX_JAX_KERNEL = jax_kernel(
            boundary_flux_y_kernel, num_outputs=2, enable_backward=True
        )
    return _BFLUX_KERNEL, _BFLUX_JAX_KERNEL


def fused_boundary_flux_y(rho_bar, V, D_bar: float, dy: float):
    """Compute the y-directed SG flux at both y-boundary faces.

    Cheaper than running the full 3D ``fused_sg_operator`` when only the
    boundary flux (for conductivity) is needed: processes 2×nx×nz cells
    instead of nx×ny×nz.

    Parameters
    ----------
    rho_bar : jax.Array, shape (nx, ny, nz), dtype float64
        Slotboom-transformed density ρ̄.
    V : jax.Array, same shape
        Electrochemical driving potential V = z×φ + μ_ex.
    D_bar : float
        Effective diffusivity D_bar = D × ρ_eq / ρ_bulk.
    dy : float
        Grid spacing in the y (transport) direction (nm).

    Returns
    -------
    J_low, J_high : jax.Array, shape (nx, nz)
        Scharfetter-Gummel flux at the low (j=0) and high (j=ny-1) y-faces.
        Mean of (J_low + J_high)/2 over (nx, nz) gives the spatially averaged
        flux used for conductivity: σ = z e ⟨J_y⟩ L_y / V_applied.
    """
    import jax.numpy as jnp
    import numpy as np

    if not WARP_AVAILABLE:
        raise RuntimeError("warp-lang not installed; compute flux via _sg_operator instead.")

    import warp as wp

    wk, jk = _build_boundary_flux_kernel()
    shape = rho_bar.shape
    nx, ny, nz = shape
    n_faces = nx * nz

    rho_flat = jnp.asarray(rho_bar, dtype=jnp.float64).reshape(-1)
    V_flat   = jnp.asarray(V,       dtype=jnp.float64).reshape(-1)

    if jk is not None:
        J_low_flat, J_high_flat = jk(
            rho_flat, V_flat, D_bar, dy, nx, ny, nz
        )
        return J_low_flat.reshape(nx, nz), J_high_flat.reshape(nx, nz)

    # CPU fallback
    wp_rho  = wp.array(np.asarray(rho_flat), dtype=wp.float64, device="cpu")
    wp_V    = wp.array(np.asarray(V_flat),   dtype=wp.float64, device="cpu")
    wp_Jlo  = wp.zeros(n_faces, dtype=wp.float64, device="cpu")
    wp_Jhi  = wp.zeros(n_faces, dtype=wp.float64, device="cpu")
    wp.launch(wk, dim=n_faces,
              inputs=[wp_rho, wp_V, wp.float64(D_bar), wp.float64(dy), nx, ny, nz],
              outputs=[wp_Jlo, wp_Jhi],
              device="cpu")
    J_low  = jnp.asarray(wp_Jlo.numpy()).reshape(nx, nz)
    J_high = jnp.asarray(wp_Jhi.numpy()).reshape(nx, nz)
    return J_low, J_high


# ============================================================================
# Gaussian lattice-density kernel
# ============================================================================

_GAUSS_KERNEL     = None
_GAUSS_JAX_KERNEL = None


def _build_gaussian_sum_kernel():
    """Build (and cache) the periodic Gaussian-sum lattice-density kernel."""
    global _GAUSS_KERNEL, _GAUSS_JAX_KERNEL
    if _GAUSS_KERNEL is not None:
        return _GAUSS_KERNEL, _GAUSS_JAX_KERNEL
    if not WARP_AVAILABLE:
        return None, None

    import warp as wp

    @wp.kernel
    def gaussian_sum_kernel(
        pos_x:   wp.array(dtype=wp.float64),  # (N,) x-coords of grid cell centres
        pos_y:   wp.array(dtype=wp.float64),  # (N,) y-coords
        pos_z:   wp.array(dtype=wp.float64),  # (N,) z-coords
        site_x:  wp.array(dtype=wp.float64),  # (M,) x-coords of lattice sites
        site_y:  wp.array(dtype=wp.float64),  # (M,) y-coords
        site_z:  wp.array(dtype=wp.float64),  # (M,) z-coords
        alpha:   wp.float64,                  # Gaussian exponent α (nm⁻²)
        prefac:  wp.float64,                  # (α/π)^{3/2}
        Lx:      wp.float64,                  # box length x (nm)
        Ly_unit: wp.float64,                  # unit-cell length y = b (nm)
        Lz_unit: wp.float64,                  # unit-cell length z = c (nm)
        rho_out: wp.array(dtype=wp.float64),  # (N,) OUTPUT
    ):
        """One thread per grid point.  Accumulates Gaussian contributions from
        all M sites using minimum-image periodicity in each direction.

        rho(r) = prefac * Σ_k exp(-α * |r - R_k|²_MIC)

        where |·|_MIC uses the smallest image convention with box lengths
        (Lx, Ly_unit, Lz_unit) — sites repeat with the unit-cell period in y
        and z, and lx in x.
        """
        tid = wp.tid()
        rx = pos_x[tid]
        ry = pos_y[tid]
        rz = pos_z[tid]

        acc = wp.float64(0.0)
        M = site_x.shape[0]
        for s in range(M):
            dx = rx - site_x[s]
            dy = ry - site_y[s]
            dz = rz - site_z[s]

            # Minimum-image in each direction
            dx = dx - wp.floor(dx / Lx      + wp.float64(0.5)) * Lx
            dy = dy - wp.floor(dy / Ly_unit + wp.float64(0.5)) * Ly_unit
            dz = dz - wp.floor(dz / Lz_unit + wp.float64(0.5)) * Lz_unit

            r2 = dx * dx + dy * dy + dz * dz
            acc = acc + prefac * wp.exp(-alpha * r2)

        rho_out[tid] = acc

    _GAUSS_KERNEL = gaussian_sum_kernel
    has_cuda = any(d.alias.startswith("cuda") for d in wp.get_devices())
    if has_cuda:
        from warp import jax_kernel
        _GAUSS_JAX_KERNEL = jax_kernel(gaussian_sum_kernel, num_outputs=1, enable_backward=True)
    return _GAUSS_KERNEL, _GAUSS_JAX_KERNEL


def fused_gaussian_sum(grid_coords, site_coords, alpha: float,
                       Lx: float, Ly_unit: float, Lz_unit: float):
    """Compute a periodic Gaussian-sum lattice density on a 3D grid.

    Replaces the Python+JAX nested-loop implementation in
    ``build_lattice_densities`` with a single GPU kernel launch.  Each grid
    point is independent, so the kernel parallelises perfectly.

    Parameters
    ----------
    grid_coords : array (N, 3), float64
        Cartesian coordinates of all N = nx×ny×nz grid cell centres (nm).
    site_coords : array (M, 3), float64
        Cartesian coordinates of the M lattice sites in one unit cell (nm).
    alpha : float
        Gaussian exponent α = 1/(2σ²) in nm⁻².
    Lx, Ly_unit, Lz_unit : float
        Periodic box lengths for minimum-image convention (nm).
        Ly_unit and Lz_unit are the unit-cell repeat lengths (b and c lattice
        constants), NOT the full simulation-box lengths.

    Returns
    -------
    jax.Array, shape (N,), float64
        ρ(r) = (α/π)^{3/2} Σ_k exp(-α |r − R_k|²_MIC) at each grid point.
    """
    import math
    import jax.numpy as jnp
    import numpy as np

    if not WARP_AVAILABLE:
        raise RuntimeError("warp-lang not installed; use the JAX Gaussian sum instead.")

    import warp as wp

    wk, jk = _build_gaussian_sum_kernel()
    N = grid_coords.shape[0]
    prefac = (alpha / math.pi) ** 1.5

    gx = jnp.asarray(grid_coords[:, 0], dtype=jnp.float64)
    gy = jnp.asarray(grid_coords[:, 1], dtype=jnp.float64)
    gz = jnp.asarray(grid_coords[:, 2], dtype=jnp.float64)
    sx = jnp.asarray(site_coords[:, 0], dtype=jnp.float64)
    sy = jnp.asarray(site_coords[:, 1], dtype=jnp.float64)
    sz = jnp.asarray(site_coords[:, 2], dtype=jnp.float64)

    if jk is not None:
        (rho_flat,) = jk(gx, gy, gz, sx, sy, sz,
                         float(alpha), float(prefac),
                         float(Lx), float(Ly_unit), float(Lz_unit))
        return rho_flat

    # CPU fallback
    wp_gx  = wp.array(np.asarray(gx), dtype=wp.float64, device="cpu")
    wp_gy  = wp.array(np.asarray(gy), dtype=wp.float64, device="cpu")
    wp_gz  = wp.array(np.asarray(gz), dtype=wp.float64, device="cpu")
    wp_sx  = wp.array(np.asarray(sx), dtype=wp.float64, device="cpu")
    wp_sy  = wp.array(np.asarray(sy), dtype=wp.float64, device="cpu")
    wp_sz  = wp.array(np.asarray(sz), dtype=wp.float64, device="cpu")
    wp_out = wp.zeros(N, dtype=wp.float64, device="cpu")
    wp.launch(wk, dim=N,
              inputs=[wp_gx, wp_gy, wp_gz, wp_sx, wp_sy, wp_sz,
                      wp.float64(alpha), wp.float64(prefac),
                      wp.float64(Lx), wp.float64(Ly_unit), wp.float64(Lz_unit)],
              outputs=[wp_out],
              device="cpu")
    return jnp.asarray(wp_out.numpy())


# ============================================================================
# Multispecies charge-density kernel
# ============================================================================

_CHARGE_KERNEL     = None
_CHARGE_JAX_KERNEL = None


def _build_charge_kernel():
    """Build (and cache) the 2-species charge accumulation kernel."""
    global _CHARGE_KERNEL, _CHARGE_JAX_KERNEL
    if _CHARGE_KERNEL is not None:
        return _CHARGE_KERNEL, _CHARGE_JAX_KERNEL
    if not WARP_AVAILABLE:
        return None, None

    import warp as wp

    @wp.kernel
    def multispecies_charge_kernel(
        rho1:     wp.array(dtype=wp.float64),  # (N,) species-1 density
        rho2:     wp.array(dtype=wp.float64),  # (N,) species-2 density
        rho_fix:  wp.array(dtype=wp.float64),  # (N,) fixed charge density
        z1:       wp.float64,                  # valence of species 1
        z2:       wp.float64,                  # valence of species 2
        rho_tot:  wp.array(dtype=wp.float64),  # (N,) OUTPUT
    ):
        """Fused total charge: ρ_tot = z1·ρ1 + z2·ρ2 + ρ_fix in one GPU pass.

        Replaces the Python loop over species + two JAX additions that produce
        two intermediate (N,) arrays per Gummel iteration's Poisson RHS build.
        """
        tid = wp.tid()
        rho_tot[tid] = z1 * rho1[tid] + z2 * rho2[tid] + rho_fix[tid]

    _CHARGE_KERNEL = multispecies_charge_kernel
    has_cuda = any(d.alias.startswith("cuda") for d in wp.get_devices())
    if has_cuda:
        from warp import jax_kernel
        _CHARGE_JAX_KERNEL = jax_kernel(
            multispecies_charge_kernel, num_outputs=1, enable_backward=True
        )
    return _CHARGE_KERNEL, _CHARGE_JAX_KERNEL


def fused_multispecies_charge(rho1, rho2, rho_fixed, z1: float, z2: float):
    """Compute total charge density ρ_total = z1·ρ1 + z2·ρ2 + ρ_fixed.

    Fuses the two species accumulation + fixed-charge addition into one GPU
    pass, eliminating the two intermediate (nx, ny, nz) arrays that the
    Python-loop-over-species approach creates per Gummel Poisson step.

    Parameters
    ----------
    rho1, rho2 : jax.Array, shape (nx, ny, nz), float64
        Mobile ion densities for species 1 (Li+) and 2 (e-).
    rho_fixed : jax.Array, same shape
        Fixed background charge density (grain-boundary charges).
    z1, z2 : float
        Ionic valences (e.g. +1 for Li+, -1 for e-).

    Returns
    -------
    jax.Array, same shape — total charge density.
    """
    import jax.numpy as jnp
    import numpy as np

    if not WARP_AVAILABLE:
        raise RuntimeError("warp-lang not installed; use z1*rho1 + z2*rho2 + rho_fixed.")

    import warp as wp

    wk, jk = _build_charge_kernel()
    shape = rho1.shape
    n = rho1.size

    r1  = jnp.asarray(rho1,      dtype=jnp.float64).reshape(-1)
    r2  = jnp.asarray(rho2,      dtype=jnp.float64).reshape(-1)
    rf  = jnp.asarray(rho_fixed, dtype=jnp.float64).reshape(-1)

    if jk is not None:
        (out_flat,) = jk(r1, r2, rf, float(z1), float(z2))
        return out_flat.reshape(shape)

    # CPU fallback
    wp_r1  = wp.array(np.asarray(r1), dtype=wp.float64, device="cpu")
    wp_r2  = wp.array(np.asarray(r2), dtype=wp.float64, device="cpu")
    wp_rf  = wp.array(np.asarray(rf), dtype=wp.float64, device="cpu")
    wp_out = wp.zeros(n, dtype=wp.float64, device="cpu")
    wp.launch(wk, dim=n,
              inputs=[wp_r1, wp_r2, wp_rf, wp.float64(z1), wp.float64(z2)],
              outputs=[wp_out],
              device="cpu")
    return jnp.asarray(wp_out.numpy()).reshape(shape)


# ============================================================================
# Gummel under-relaxation + convergence-error kernel
# ============================================================================

_RELAX_KERNEL     = None
_RELAX_JAX_KERNEL = None


def _build_relax_kernel():
    """Build (and cache) the fused Gummel relaxation+error kernel."""
    global _RELAX_KERNEL, _RELAX_JAX_KERNEL
    if _RELAX_KERNEL is not None:
        return _RELAX_KERNEL, _RELAX_JAX_KERNEL
    if not WARP_AVAILABLE:
        return None, None

    import warp as wp

    @wp.kernel
    def gummel_relax_kernel(
        phi_new:    wp.array(dtype=wp.float64),  # (N,) proposed φ
        phi_old:    wp.array(dtype=wp.float64),  # (N,) previous φ
        rho_new:    wp.array(dtype=wp.float64),  # (N,) proposed ρ
        rho_old:    wp.array(dtype=wp.float64),  # (N,) previous ρ
        lam_phi:    wp.float64,                  # φ under-relaxation factor
        lam_rho:    wp.float64,                  # ρ under-relaxation factor
        phi_out:    wp.array(dtype=wp.float64),  # (N,) OUTPUT: relaxed φ
        rho_out:    wp.array(dtype=wp.float64),  # (N,) OUTPUT: relaxed ρ
        err_phi:    wp.array(dtype=wp.float64),  # (N,) OUTPUT: |φ_out - φ_old|
        err_rho:    wp.array(dtype=wp.float64),  # (N,) OUTPUT: |ρ_out - ρ_old|
    ):
        """Fused Gummel relaxation + pointwise convergence errors.

        φ_out  = λ_φ · φ_new  + (1-λ_φ) · φ_old
        ρ_out  = λ_ρ · ρ_new  + (1-λ_ρ) · ρ_old
        err_φ  = |φ_out - φ_old|
        err_ρ  = |ρ_out - ρ_old|

        Replaces 4 separate JAX elementwise ops (2 relaxations + 2 abs-diffs)
        and their intermediate array allocations with one GPU pass.
        Caller takes jnp.max over err_phi / err_rho for scalar convergence.
        """
        tid = wp.tid()
        p_out = lam_phi * phi_new[tid] + (wp.float64(1.0) - lam_phi) * phi_old[tid]
        r_out = lam_rho * rho_new[tid] + (wp.float64(1.0) - lam_rho) * rho_old[tid]
        phi_out[tid] = p_out
        rho_out[tid] = r_out
        err_phi[tid] = wp.abs(p_out - phi_old[tid])
        err_rho[tid] = wp.abs(r_out - rho_old[tid])

    _RELAX_KERNEL = gummel_relax_kernel
    has_cuda = any(d.alias.startswith("cuda") for d in wp.get_devices())
    if has_cuda:
        from warp import jax_kernel
        _RELAX_JAX_KERNEL = jax_kernel(
            gummel_relax_kernel, num_outputs=4, enable_backward=True
        )
    return _RELAX_KERNEL, _RELAX_JAX_KERNEL


def fused_gummel_relax(phi_new, phi_old, rho_new, rho_old,
                       lam_phi: float, lam_rho: float):
    """Fused Gummel under-relaxation and convergence-error computation.

    Performs:
        φ_out = λ_φ·φ_new + (1−λ_φ)·φ_old
        ρ_out = λ_ρ·ρ_new + (1−λ_ρ)·ρ_old
        err_φ = |φ_out − φ_old|  (pointwise; caller calls jnp.max)
        err_ρ = |ρ_out − ρ_old|  (pointwise)

    in one GPU pass, replacing 4 separate JAX elementwise operations and
    their intermediate arrays.  Called once per Gummel iteration.

    Parameters
    ----------
    phi_new, phi_old : jax.Array, shape (nx, ny, nz), float64
    rho_new, rho_old : jax.Array, same shape
    lam_phi, lam_rho : float — under-relaxation factors ∈ (0, 1].

    Returns
    -------
    phi_out, rho_out, err_phi, err_rho : jax.Array, same shape each.
    """
    import jax.numpy as jnp
    import numpy as np

    if not WARP_AVAILABLE:
        raise RuntimeError("warp-lang not installed; use JAX elementwise ops.")

    import warp as wp

    wk, jk = _build_relax_kernel()
    shape = phi_new.shape
    n = phi_new.size

    pn = jnp.asarray(phi_new, dtype=jnp.float64).reshape(-1)
    po = jnp.asarray(phi_old, dtype=jnp.float64).reshape(-1)
    rn = jnp.asarray(rho_new, dtype=jnp.float64).reshape(-1)
    ro = jnp.asarray(rho_old, dtype=jnp.float64).reshape(-1)

    if jk is not None:
        phi_o, rho_o, ep, er = jk(pn, po, rn, ro, lam_phi, lam_rho)
        return phi_o.reshape(shape), rho_o.reshape(shape), ep.reshape(shape), er.reshape(shape)

    # CPU fallback
    wp_pn  = wp.array(np.asarray(pn), dtype=wp.float64, device="cpu")
    wp_po  = wp.array(np.asarray(po), dtype=wp.float64, device="cpu")
    wp_rn  = wp.array(np.asarray(rn), dtype=wp.float64, device="cpu")
    wp_ro  = wp.array(np.asarray(ro), dtype=wp.float64, device="cpu")
    wp_po_out = wp.zeros(n, dtype=wp.float64, device="cpu")
    wp_ro_out = wp.zeros(n, dtype=wp.float64, device="cpu")
    wp_ep     = wp.zeros(n, dtype=wp.float64, device="cpu")
    wp_er     = wp.zeros(n, dtype=wp.float64, device="cpu")
    wp.launch(wk, dim=n,
              inputs=[wp_pn, wp_po, wp_rn, wp_ro,
                      wp.float64(lam_phi), wp.float64(lam_rho)],
              outputs=[wp_po_out, wp_ro_out, wp_ep, wp_er],
              device="cpu")
    return (
        jnp.asarray(wp_po_out.numpy()).reshape(shape),
        jnp.asarray(wp_ro_out.numpy()).reshape(shape),
        jnp.asarray(wp_ep.numpy()).reshape(shape),
        jnp.asarray(wp_er.numpy()).reshape(shape),
    )
