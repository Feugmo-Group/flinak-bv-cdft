"""
Density → external potential via Boltzmann inversion, plus resampling onto
the solver Grid.

    V_ext(r) = −kT ln[ρ(r) / ρ_ref]

Voxels the MD never visits carry no information: they are assigned a finite
cap V_cap (default 30 kT — high enough to be effectively excluded, low
enough that exp(−V) stays representable in the Slotboom solve), optionally
replaced by a smooth harmonic growth away from the visited region.
"""

from functools import partial
from typing import Optional, Tuple

import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float

from ionax.core.constants import KB_EV
from ionax.core.state import Grid


# ── Boltzmann inversion ──────────────────────────────────────────────────────

def _harmonic_fill(
    V: Float[Array, "nx ny nz"],
    visited: Bool[Array, "nx ny nz"],
    curvature: float,
    layer_thickness: float,
    v_cap: float,
    n_layers: int,
) -> Float[Array, "nx ny nz"]:
    """Extend V into unvisited voxels with harmonic (quadratic) growth.

    Layer-by-layer morphological dilation: at layer ℓ, every unvisited voxel
    with at least one filled 6-neighbour gets the mean of those neighbours
    plus the harmonic increment ½c[(ℓh)² − ((ℓ−1)h)²], where h is the layer
    thickness (≈ voxel size).  This approximates V_edge + ½c·d² with d the
    distance to the visited region — a physically motivated stand-in for the
    steep repulsive walls MD sampling cannot resolve.  Result is capped at
    v_cap.  Fixed iteration count → JIT-compatible.
    """
    filled = visited

    def one_layer(carry, ell):
        V_c, filled_c = carry
        neigh_sum = jnp.zeros_like(V_c)
        neigh_cnt = jnp.zeros_like(V_c)
        for axis in range(3):
            for shift in (-1, 1):
                f = jnp.roll(filled_c, shift, axis=axis)
                v = jnp.roll(V_c, shift, axis=axis)
                neigh_sum = neigh_sum + jnp.where(f, v, 0.0)
                neigh_cnt = neigh_cnt + f.astype(V_c.dtype)
        frontier = (~filled_c) & (neigh_cnt > 0)
        d_prev = (ell - 1.0) * layer_thickness
        d_new = ell * layer_thickness
        increment = 0.5 * curvature * (d_new**2 - d_prev**2)
        v_new = neigh_sum / jnp.maximum(neigh_cnt, 1.0) + increment
        V_c = jnp.where(frontier, jnp.minimum(v_new, v_cap), V_c)
        filled_c = filled_c | frontier
        return (V_c, filled_c), None

    (V_out, _), _ = jax.lax.scan(
        one_layer, (V, filled), jnp.arange(1, n_layers + 1, dtype=V.dtype)
    )
    return V_out


@partial(jax.jit, static_argnames=("harmonic_extrapolation", "n_fill_layers"))
def boltzmann_invert(
    rho: Float[Array, "nx ny nz"],
    rho_ref: float,
    temperature: float,
    floor: float = 1e-12,
    v_cap_kT: float = 30.0,
    harmonic_extrapolation: bool = False,
    curvature: Optional[float] = None,
    layer_thickness: float = 1.0,
    n_fill_layers: int = 16,
) -> Float[Array, "nx ny nz"]:
    """Boltzmann-invert a one-body density into an external potential [eV].

        V_ext(r) = −kT ln[ρ(r)/ρ_ref]

    Args:
        rho: One-body number density on the MD cell grid.
        rho_ref: Reference density (e.g. mean ρ̄ over the cell); V_ext = 0
                 where ρ = ρ_ref.
        temperature: MD sampling temperature in Kelvin (sets kT).
        floor: Relative density floor — ρ/ρ_ref below this counts as
               "unvisited" and is clamped before the log.
        v_cap_kT: Cap (in kT units) applied everywhere; unvisited voxels are
                  set to exactly this cap.  Default 30 kT keeps exp(±V)
                  finite in the downstream Slotboom transform.
        harmonic_extrapolation: If True, replace the flat cap in unvisited
            regions with harmonic growth ½c·d² from the visited boundary
            (still capped at v_cap_kT).
        curvature: Harmonic curvature c in eV/[length unit]²; default
                   2 kT / layer_thickness².
        layer_thickness: Distance per dilation layer (≈ voxel size), same
                         length unit as the density grid.
        n_fill_layers: Number of dilation layers (static; JIT-compiled).

    Returns:
        V_ext in eV, same shape as rho.  Convert to solver (kT) units with
        ``ionax.landscape.adapter.to_external_potential``.
    """
    kT = KB_EV * temperature  # eV
    v_cap = v_cap_kT * kT

    ratio = rho / rho_ref
    visited = ratio > floor
    V = -kT * jnp.log(jnp.maximum(ratio, floor))
    V = jnp.minimum(V, v_cap)
    V = jnp.where(visited, V, v_cap)

    if harmonic_extrapolation:
        c = 2.0 * kT / layer_thickness**2 if curvature is None else curvature
        # Start the fill from the visited values; unvisited voxels that the
        # dilation never reaches keep the cap.
        V = _harmonic_fill(
            jnp.where(visited, V, v_cap),
            visited,
            c,
            layer_thickness,
            v_cap,
            n_fill_layers,
        )

    return V


# ── Resampling onto the solver Grid ──────────────────────────────────────────

@jax.jit
def _trilinear_periodic(
    field: Float[Array, "nx ny nz"],
    frac: Float[Array, "n 3"],
) -> Float[Array, "n"]:
    """Trilinear interpolation of a periodic voxel field at fractional coords.

    Samples are taken to live at voxel centres (i + ½)/n; indices wrap
    periodically, so fractional coordinates outside [0, 1) tile the cell
    (supercell evaluation for free).
    """
    shape = jnp.asarray(field.shape)
    u = frac * shape - 0.5
    i0 = jnp.floor(u).astype(jnp.int32)
    w = u - i0

    def gather(di, dj, dk):
        ii = jnp.mod(i0[:, 0] + di, field.shape[0])
        jj = jnp.mod(i0[:, 1] + dj, field.shape[1])
        kk = jnp.mod(i0[:, 2] + dk, field.shape[2])
        return field[ii, jj, kk]

    wx, wy, wz = w[:, 0], w[:, 1], w[:, 2]
    out = jnp.zeros(frac.shape[0], dtype=field.dtype)
    for di in (0, 1):
        for dj in (0, 1):
            for dk in (0, 1):
                weight = (
                    (wx if di else 1.0 - wx)
                    * (wy if dj else 1.0 - wy)
                    * (wz if dk else 1.0 - wz)
                )
                out = out + weight * gather(di, dj, dk)
    return out


def resample_to_grid(
    V_ext: Float[Array, "mx my mz"],
    source_cell: Float[Array, "3 3"],
    target_grid: Grid,
    source_unit_to_nm: float = 1.0,
    origin: Tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Float[Array, "nx ny nz"]:
    """Resample an MD-cell field onto an ionax solver Grid (trilinear, periodic).

    Every target grid point (nm) is mapped to fractional coordinates of the
    source cell; periodic wrapping means a solver domain larger than the MD
    cell is tiled automatically with the source periodicity (amorphous-cell
    supercell tiling).  JAX / jit-able end to end.

    Args:
        V_ext: Field on the MD cell grid (values at voxel centres).
        source_cell: MD lattice vectors as rows (3, 3).
        target_grid: ionax ``Grid`` (coordinates in nm, voxel centres).
        source_unit_to_nm: Length-unit conversion for source_cell
            (Å trajectories: 0.1; already-nm cells: 1.0).
        origin: Offset (nm) of the target grid origin inside the source cell.

    Returns:
        Field on target_grid.shape.
    """
    cell_nm = jnp.asarray(source_cell) * source_unit_to_nm
    X, Y, Z = target_grid.meshgrid()
    pts = jnp.stack(
        [X.ravel() + origin[0], Y.ravel() + origin[1], Z.ravel() + origin[2]],
        axis=-1,
    )
    frac = pts @ jnp.linalg.inv(cell_nm)
    values = _trilinear_periodic(jnp.asarray(V_ext), frac)
    return values.reshape(target_grid.shape)
