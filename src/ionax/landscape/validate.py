"""
Validation utilities for MLIP-derived landscapes.

Two cross-checks from the Project Plan (Phase 1):
  1. ``landscape_barriers`` — migration barriers along a transport axis
     extracted from V_ext(r), to compare against MLIP-NEB saddle points.
  2. ``overlap_check`` — continuum-predicted vs MD-measured D(T) in the
     high-T window where both methods converge.
"""

from typing import Dict, Union

import jax.numpy as jnp
from jaxtyping import Array, Float


def landscape_barriers(
    V_ext: Float[Array, "nx ny nz"],
    axis: int = 1,
) -> Dict[str, Union[float, Array]]:
    """Minimum-energy-path barrier along a transport axis.

    For each slice perpendicular to ``axis``, take the minimum of V_ext over
    the slice — the resulting 1D profile V_mep(s) is the lower envelope any
    migrating ion can follow (a cheap but rigorous lower bound on the true
    3D MEP that becomes exact when the channel is simply connected).  The
    reported barrier is the peak-to-valley height of that profile, the
    quantity to cross-check against MLIP-NEB values.

    Args:
        V_ext: External potential (any energy unit; output is in the same
               unit — use eV to compare with NEB directly).
        axis: Transport axis (ionax convention: y = 1).

    Returns:
        Dict with:
          "barrier":    max(V_mep) − min(V_mep)  (float)
          "profile":    the 1D MEP profile along the axis (Array)
          "s_max_index" / "s_min_index": profile argmax/argmin (ints).
    """
    other_axes = tuple(i for i in range(V_ext.ndim) if i != axis)
    profile = jnp.min(V_ext, axis=other_axes)
    return {
        "barrier": float(jnp.max(profile) - jnp.min(profile)),
        "profile": profile,
        "s_max_index": int(jnp.argmax(profile)),
        "s_min_index": int(jnp.argmin(profile)),
    }


def overlap_check(
    D_continuum: Float[Array, "n_T"],
    D_md: Float[Array, "n_T"],
    T_window: Float[Array, "n_T"],
    tol_decades: float = 0.5,
) -> Dict[str, Union[bool, float, Array]]:
    """Compare continuum-predicted vs MD-measured D(T) in the overlap window.

    Both inputs are sampled at the same temperatures ``T_window`` — the
    high-T range (typically 500–800 K) where direct MLIP-MD converges and
    the continuum landscape solver also runs.  Agreement here is the
    consistency condition licensing the continuum extrapolation down to the
    200–400 K range MD cannot reach.

    Args:
        D_continuum: Continuum-solver diffusivities/conductivity-derived D.
        D_md: MD (MSD-derived) diffusivities, same units.
        T_window: Temperatures (K) of the overlap window.
        tol_decades: Pass threshold on the max |log₁₀(D_cont/D_md)|.

    Returns:
        Dict with per-T log-ratios and summary statistics:
          "log10_ratio":   log₁₀(D_continuum/D_md) per temperature
          "mean_decades":  mean of log-ratios (systematic bias)
          "rms_decades":   RMS deviation in decades
          "max_decades":   worst-case |log-ratio|
          "consistent":    max_decades <= tol_decades
          "T_window":      echo of the temperatures.
    """
    D_c = jnp.asarray(D_continuum, dtype=jnp.float64)
    D_m = jnp.asarray(D_md, dtype=jnp.float64)
    T = jnp.asarray(T_window, dtype=jnp.float64)
    if D_c.shape != D_m.shape or D_c.shape != T.shape:
        raise ValueError(
            f"Shape mismatch: D_continuum {D_c.shape}, D_md {D_m.shape}, "
            f"T_window {T.shape}"
        )

    log_ratio = jnp.log10(D_c) - jnp.log10(D_m)
    max_dec = float(jnp.max(jnp.abs(log_ratio)))
    return {
        "log10_ratio": log_ratio,
        "mean_decades": float(jnp.mean(log_ratio)),
        "rms_decades": float(jnp.sqrt(jnp.mean(log_ratio**2))),
        "max_decades": max_dec,
        "consistent": bool(max_dec <= tol_decades),
        "T_window": T,
    }
