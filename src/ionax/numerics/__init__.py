"""
Numerical methods for PNP-cDFT.

All operations are JAX-compatible for GPU acceleration.
"""

from ionax.numerics.convolution import (
    convolve_fft,
    convolve_fft_with_kernel,
    batch_convolve_fft,
    spherical_shell_integral_single,
    laplacian_7pt,
    gradient_central,
    divergence,
    diffusion_operator,
    build_poisson_kernel,
    solve_poisson_fft,
    slotboom_transform,
    inverse_slotboom,
    slotboom_diffusion_coeff,
    relaxation_update,
    tree_add,
    tree_scale,
    tree_norm,
)

__all__ = [
    "convolve_fft",
    "convolve_fft_with_kernel",
    "batch_convolve_fft",
    "spherical_shell_integral_single",
    "laplacian_7pt",
    "gradient_central",
    "divergence",
    "diffusion_operator",
    "build_poisson_kernel",
    "solve_poisson_fft",
    "slotboom_transform",
    "inverse_slotboom",
    "slotboom_diffusion_coeff",
    "relaxation_update",
    "tree_add",
    "tree_scale",
    "tree_norm",
]
