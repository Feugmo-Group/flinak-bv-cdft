"""Optional NVIDIA Warp GPU backend for ionax.

Exposes:
  - ``WARP_AVAILABLE``: bool set at import time (never raises).
  - ``get_warp_device(prefer="cuda")``: choose a Warp device.
  - ``fused_phi_esfmt``: JAX-callable esFMT free-energy density Φ.
  - ``fused_sg_operator``: JAX-callable Scharfetter-Gummel NP operator Aρ=−∇·F.
  - ``fused_slotboom_transform``: fused ρ̄ = clamp(ρ × exp(V), 0, rho_max).
  - ``fused_boundary_flux_y``: SG flux at both y-boundary faces (conductivity).

Warp is strictly optional — importing this package never fails if warp-lang
is missing; WARP_AVAILABLE becomes False and all callers fall back to JAX.
"""

WARP_AVAILABLE = False
WARP_VERSION = None

try:
    import warp as _wp  # noqa: F401

    WARP_AVAILABLE = True
    WARP_VERSION = getattr(_wp, "__version__", "unknown")
except ImportError:
    pass


def get_warp_device(prefer: str = "cuda"):
    """Return a Warp device, preferring CUDA if available, else CPU."""
    if not WARP_AVAILABLE:
        return None
    import warp as wp

    devices = [d.alias for d in wp.get_devices()]
    if prefer == "cuda" and any(d.startswith("cuda") for d in devices):
        return next(d for d in wp.get_devices() if d.alias.startswith("cuda"))
    return wp.get_device("cpu")


from ionax.warp_backend.kernels import (  # noqa: E402
    fused_phi_esfmt,
    fused_sg_operator,
    fused_slotboom_transform,
    fused_boundary_flux_y,
    fused_gaussian_sum,
    fused_multispecies_charge,
    fused_gummel_relax,
)

__all__ = [
    "WARP_AVAILABLE",
    "WARP_VERSION",
    "get_warp_device",
    "fused_phi_esfmt",
    "fused_sg_operator",
    "fused_slotboom_transform",
    "fused_boundary_flux_y",
    "fused_gaussian_sum",
    "fused_multispecies_charge",
    "fused_gummel_relax",
]
