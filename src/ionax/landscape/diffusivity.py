"""
Position-dependent diffusivity D(r) from MD trajectories.

Simple, honest first version (Project Plan Phase 1): a voxel-local MSD
estimate — every displacement over a lag window is credited to the voxel
where it started, giving

    D(r) = ⟨|Δr(τ)|²⟩_r / (6 τ)

plus a constant-D fallback with a scalar correlation factor for when hop
statistics are too sparse (the usual case for poor conductors, which is the
entire point of this project).

Units are the caller's: positions in L, dt in T → D in L²/T
(Å + ps → Å²/ps; multiply by 1e-4 for cm²/s).
"""

from functools import partial
from typing import Optional, Tuple, Union

import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float


@partial(jax.jit, static_argnums=(2,))
def _bin_msd(
    start_positions: Float[Array, "m 3"],
    r2: Float[Array, "m"],
    grid_shape: Tuple[int, int, int],
    cell: Float[Array, "3 3"],
    weights: Float[Array, "m"],
) -> Tuple[Float[Array, "nx ny nz"], Float[Array, "nx ny nz"]]:
    """Scatter-add squared displacements and counts onto start voxels."""
    n = jnp.asarray(grid_shape)
    frac = jnp.mod(start_positions @ jnp.linalg.inv(cell), 1.0)
    idx = jnp.clip(jnp.floor(frac * n).astype(jnp.int32), 0, n - 1)
    r2_sum = jnp.zeros(grid_shape).at[idx[:, 0], idx[:, 1], idx[:, 2]].add(
        r2 * weights
    )
    counts = jnp.zeros(grid_shape).at[idx[:, 0], idx[:, 1], idx[:, 2]].add(
        weights
    )
    return r2_sum, counts


def local_diffusivity_msd(
    trajectory: Float[Array, "n_frames n_atoms 3"],
    cell: Float[Array, "3 3"],
    grid_shape: Tuple[int, int, int],
    dt: float,
    lag: int = 1,
    species_mask: Optional[Bool[Array, "n_atoms"]] = None,
    min_counts: int = 5,
    fill_value: Optional[float] = None,
) -> Tuple[Float[Array, "nx ny nz"], Float[Array, "nx ny nz"]]:
    """Voxel-local diffusivity from lag-time MSD (residence-weighted).

    For every ordered frame pair (t, t+lag), the minimum-image squared
    displacement of each selected atom is credited to the voxel containing
    its position at time t.  This is the hop-count/residence-time picture in
    its simplest continuous form: voxels where ions sit still get small D,
    voxels ions traverse quickly get large D.

    Args:
        trajectory: Positions (n_frames, n_atoms, 3).  May be wrapped or
            unwrapped — displacements are re-wrapped by minimum image, so
            ``lag·dt`` must be short enough that no ion moves more than half
            a cell (true by construction for solid electrolytes).
        cell: Lattice vectors as rows (3, 3).
        grid_shape: Voxel resolution for D(r).
        dt: Time between consecutive frames.
        lag: Lag in frames for the MSD window.
        species_mask: Optional boolean mask over atoms (e.g. Li only).
        min_counts: Voxels with fewer displacement samples than this are
            replaced by ``fill_value``.
        fill_value: Value for under-sampled voxels; default = global mean D
            over well-sampled voxels (constant-D fallback per voxel).

    Returns:
        (D_grid, counts): local diffusivity and per-voxel sample counts.
    """
    traj = jnp.asarray(trajectory)
    cell = jnp.asarray(cell)
    inv_cell = jnp.linalg.inv(cell)

    disp = traj[lag:] - traj[:-lag]                     # (m_frames, n_atoms, 3)
    frac_d = disp @ inv_cell
    frac_d = frac_d - jnp.round(frac_d)                 # minimum image
    disp = frac_d @ cell
    r2 = jnp.sum(disp * disp, axis=-1)                  # (m_frames, n_atoms)

    starts = traj[:-lag].reshape(-1, 3)
    r2_flat = r2.reshape(-1)
    if species_mask is None:
        weights = jnp.ones(r2_flat.shape[0])
    else:
        mask = jnp.asarray(species_mask, dtype=traj.dtype)
        weights = jnp.tile(mask, r2.shape[0])

    r2_sum, counts = _bin_msd(starts, r2_flat, grid_shape, cell, weights)

    tau = lag * dt
    D_raw = r2_sum / (6.0 * tau * jnp.maximum(counts, 1.0))

    sampled = counts >= min_counts
    if fill_value is None:
        n_sampled = jnp.maximum(jnp.sum(sampled), 1)
        fill = jnp.sum(jnp.where(sampled, D_raw, 0.0)) / n_sampled
    else:
        fill = jnp.asarray(fill_value)
    D_grid = jnp.where(sampled, D_raw, fill)

    return D_grid, counts


def constant_diffusivity(
    D0: float,
    correlation_factor: float = 1.0,
    grid_shape: Optional[Tuple[int, int, int]] = None,
) -> Union[float, Float[Array, "nx ny nz"]]:
    """Constant-D fallback: D = f · D₀.

    The scalar correlation factor f absorbs correlated-hopping physics
    (Haven ratio ≠ 1) that a mean-field transport solver misses; calibrate
    it against a short high-T MLIP-MD run (Project Plan Phase 1).

    Args:
        D0: Bare diffusion coefficient (caller's units, e.g. cm²/s).
        correlation_factor: Multiplicative correction f (default 1).
        grid_shape: If given, broadcast to a full D(r) array; otherwise
            return the scalar.
    """
    D = correlation_factor * D0
    if grid_shape is None:
        return D
    return jnp.full(grid_shape, D)


@jax.jit
def effective_diffusivity_1d(
    V_kT: Float[Array, "n"],
    D0: float = 1.0,
) -> Float[Array, ""]:
    """Lifson–Jackson effective diffusivity for 1D transport in a periodic
    free-energy landscape V(z) (kT units, one period sampled on n points):

        D_eff = D₀ / ( ⟨e^{+V}⟩ · ⟨e^{−V}⟩ )

    Exact for 1D diffusion in a periodic potential, and fully differentiable
    — the basis for gradient-based landscape/inverse design (Project Plan
    Phase 3). Reduces to D₀ for a flat landscape and falls off ≈ e^{−ΔV} for
    a barrier of height ΔV. Conductivity follows via Nernst–Einstein σ ∝ n·D_eff.
    """
    boltz_plus = jnp.mean(jnp.exp(V_kT))
    boltz_minus = jnp.mean(jnp.exp(-V_kT))
    return D0 / (boltz_plus * boltz_minus)
