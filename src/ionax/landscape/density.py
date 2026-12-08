"""
MD trajectory → Li one-body density ρ(r).

Pipeline:
  1. ``iter_extxyz`` streams frames from an extended-XYZ trajectory
     (uses ASE if importable, otherwise a minimal built-in parser).
  2. ``accumulate_density`` histograms selected atoms onto a periodic grid
     using fractional-coordinate binning (JAX, JIT-compiled).
  3. ``density_from_frames`` drives the streaming accumulation and
     normalises counts to a number density.
  4. ``gaussian_smooth_fft`` applies a periodic Gaussian blur in Fourier
     space (same FFT conventions as ``ionax.numerics.convolution``).

Unit convention: positions/cells carry whatever length unit the trajectory
uses (Å for typical MLIP-MD).  Everything downstream is unit-consistent as
long as widths and voxel volumes use the same unit; ``resample_to_grid``
(boltzmann.py) performs the Å → nm conversion onto the solver Grid.
"""

from functools import partial
from typing import Iterable, Iterator, NamedTuple, Optional, Tuple

import numpy as np
import jax
import jax.numpy as jnp
from jaxtyping import Array, Bool, Float


class Frame(NamedTuple):
    """One MD snapshot.

    Attributes:
        symbols: Chemical symbols, length n_atoms.
        positions: Cartesian positions, shape (n_atoms, 3).
        cell: Lattice vectors as rows, shape (3, 3), i.e. r = f @ cell
              for fractional coordinates f.
    """
    symbols: Tuple[str, ...]
    positions: Float[np.ndarray, "n_atoms 3"]
    cell: Float[np.ndarray, "3 3"]


# ── extxyz frame loader ──────────────────────────────────────────────────────

def _parse_lattice(comment: str) -> np.ndarray:
    """Extract the 3×3 cell from an extxyz comment line (Lattice="...")."""
    key = "Lattice="
    idx = comment.find(key)
    if idx < 0:
        raise ValueError(
            f"extxyz comment line has no Lattice= entry: {comment!r}"
        )
    rest = comment[idx + len(key):]
    quote = rest[0]
    if quote in ("'", '"'):
        value = rest[1:rest.index(quote, 1)]
    else:  # unquoted (non-standard but seen in the wild): take 9 tokens
        value = " ".join(rest.split()[:9])
    numbers = [float(tok) for tok in value.split()]
    if len(numbers) != 9:
        raise ValueError(f"Lattice entry must have 9 numbers, got {numbers}")
    return np.array(numbers, dtype=np.float64).reshape(3, 3)


def _iter_extxyz_builtin(path: str) -> Iterator[Frame]:
    """Minimal streaming extxyz reader (no ASE dependency).

    Assumes the common layout ``species x y z ...`` per atom line, which is
    the default Properties ordering written by ASE and most MD codes.
    """
    with open(path, "r") as fh:
        while True:
            header = fh.readline()
            if not header.strip():
                return
            n_atoms = int(header.strip())
            comment = fh.readline()
            cell = _parse_lattice(comment)
            symbols = []
            positions = np.empty((n_atoms, 3), dtype=np.float64)
            for i in range(n_atoms):
                parts = fh.readline().split()
                symbols.append(parts[0])
                positions[i] = [float(parts[1]), float(parts[2]), float(parts[3])]
            yield Frame(tuple(symbols), positions, cell)


def _iter_extxyz_ase(path: str) -> Iterator[Frame]:
    """Streaming reader via ASE (used automatically when ASE is installed)."""
    from ase.io import iread

    for atoms in iread(path, index=":"):
        yield Frame(
            tuple(atoms.get_chemical_symbols()),
            np.asarray(atoms.get_positions(), dtype=np.float64),
            np.asarray(atoms.get_cell()[:], dtype=np.float64),
        )


def iter_extxyz(path: str, use_ase: Optional[bool] = None) -> Iterator[Frame]:
    """Stream Frames from an extended-XYZ trajectory file.

    Args:
        path: Trajectory file path.
        use_ase: Force (True) or forbid (False) the ASE backend.
                 Default None: use ASE when importable, else the built-in
                 minimal parser.
    """
    if use_ase is None:
        try:
            import ase.io  # noqa: F401
            use_ase = True
        except ImportError:
            use_ase = False
    return _iter_extxyz_ase(path) if use_ase else _iter_extxyz_builtin(path)


# ── LAMMPS dump loader ───────────────────────────────────────────────────────

def iter_lammpstrj(
    path: str,
    type_map: Optional[dict] = None,
    every: int = 1,
    default_symbol: str = "X",
) -> Iterator[Frame]:
    """Stream Frames from a LAMMPS text dump (``dump ... custom``).

    Handles the standard ITEM: layout with per-frame box bounds.  Orthogonal
    boxes only (``BOX BOUNDS pp pp pp``); triclinic dumps (``xy xz yz`` in
    the bounds header) raise.  Positions may be ``x y z`` (wrapped or not —
    downstream binning wraps fractionally) or ``xs ys zs`` (scaled).

    Symbols are taken from an ``element`` column when the dump provides one
    (``dump_modify ... element ...``); otherwise the integer ``type`` column
    is mapped through ``type_map`` (e.g. ``{1: "Li", 2: "P", 3: "S", 4: "S"}``).
    With neither available (e.g. a single-species group dump written as
    ``dump grp custom N file id x y z``), every atom gets ``default_symbol``
    — set it to the species you dumped (e.g. ``"Li"``).

    Args:
        path: Dump file path.
        type_map: Optional {type_int: symbol} used when no element column.
        every: Keep every N-th frame (stride subsampling for dense dumps).
        default_symbol: Symbol assigned when the dump has neither an element
            nor a type column.

    Yields:
        Frame per (retained) snapshot, positions in the dump's length unit.
    """
    with open(path, "r") as fh:
        frame_index = 0
        while True:
            line = fh.readline()
            if not line:
                return
            if not line.startswith("ITEM: TIMESTEP"):
                continue
            fh.readline()  # timestep value
            item = fh.readline()  # ITEM: NUMBER OF ATOMS
            if not item.startswith("ITEM: NUMBER OF ATOMS"):
                raise ValueError(f"Unexpected dump layout: {item!r}")
            n_atoms = int(fh.readline())

            bounds_header = fh.readline()  # ITEM: BOX BOUNDS ...
            if "xy" in bounds_header:
                raise ValueError(
                    "Triclinic LAMMPS dumps are not supported by "
                    "iter_lammpstrj; convert to extxyz (e.g. via ASE/OVITO) "
                    "and use iter_extxyz."
                )
            lo = np.empty(3)
            hi = np.empty(3)
            for d in range(3):
                parts = fh.readline().split()
                lo[d], hi[d] = float(parts[0]), float(parts[1])

            atoms_header = fh.readline()  # ITEM: ATOMS col1 col2 ...
            columns = atoms_header.split()[2:]
            col = {name: i for i, name in enumerate(columns)}
            if all(c in col for c in ("x", "y", "z")):
                xyz_cols = (col["x"], col["y"], col["z"])
                scaled = False
            elif all(c in col for c in ("xs", "ys", "zs")):
                xyz_cols = (col["xs"], col["ys"], col["zs"])
                scaled = True
            else:
                raise ValueError(
                    f"Dump must contain x y z or xs ys zs columns, got {columns}"
                )
            elem_col = col.get("element")
            type_col = col.get("type")

            keep = frame_index % every == 0
            frame_index += 1
            if not keep:
                for _ in range(n_atoms):
                    fh.readline()
                continue

            # Vectorised block parse: one big split + column slicing is
            # ~10× faster than per-line float() for multi-GB dumps.
            block = "".join(fh.readline() for _ in range(n_atoms))
            tokens = np.array(block.split()).reshape(n_atoms, len(columns))
            positions = tokens[:, list(xyz_cols)].astype(np.float64)
            if elem_col is not None:
                symbols = tuple(tokens[:, elem_col])
            elif type_col is not None:
                types = tokens[:, type_col].astype(np.int32)
                if type_map is not None:
                    symbols = tuple(type_map[int(t)] for t in types)
                else:
                    symbols = tuple(str(int(t)) for t in types)
            else:
                symbols = (default_symbol,) * n_atoms

            box = hi - lo
            cell = np.diag(box)
            if scaled:
                positions = positions * box
            else:
                positions = positions - lo  # shift box origin to 0

            yield Frame(symbols, positions, cell)


# ── histogram accumulation (JAX) ─────────────────────────────────────────────

@partial(jax.jit, static_argnums=(2,))
def accumulate_density(
    positions: Float[Array, "n_atoms 3"],
    cell: Float[Array, "3 3"],
    grid_shape: Tuple[int, int, int],
    species_mask: Optional[Bool[Array, "n_atoms"]] = None,
) -> Float[Array, "nx ny nz"]:
    """Histogram atom positions onto a periodic grid (raw counts).

    Positions are converted to fractional coordinates (f = r @ cell⁻¹,
    works for triclinic cells), wrapped into [0, 1), and binned onto a
    ``grid_shape`` voxel grid.  Fully vectorised scatter-add; JIT-compiled
    with the grid shape static.

    Args:
        positions: Cartesian positions (n_atoms, 3).
        cell: Lattice vectors as rows (3, 3).
        grid_shape: (nx, ny, nz) voxel counts.
        species_mask: Optional boolean mask selecting which atoms to count
                      (e.g. Li only).  None counts every atom.

    Returns:
        Voxel occupation counts, shape grid_shape.
    """
    positions = jnp.asarray(positions)
    cell = jnp.asarray(cell)
    n = jnp.asarray(grid_shape)

    frac = positions @ jnp.linalg.inv(cell)
    frac = jnp.mod(frac, 1.0)
    idx = jnp.clip(jnp.floor(frac * n).astype(jnp.int32), 0, n - 1)

    if species_mask is None:
        weights = jnp.ones(positions.shape[0])
    else:
        weights = jnp.asarray(species_mask, dtype=positions.dtype)

    counts = jnp.zeros(grid_shape, dtype=positions.dtype)
    return counts.at[idx[:, 0], idx[:, 1], idx[:, 2]].add(weights)


def density_from_frames(
    frames: Iterable[Frame],
    grid_shape: Tuple[int, int, int],
    species: str = "Li",
    smoothing_width: Optional[float] = 0.4,
) -> Tuple[Float[Array, "nx ny nz"], Float[Array, "3 3"], int]:
    """Accumulate a one-body number density from a stream of MD frames.

    The frame iterator is consumed one frame at a time, so arbitrarily long
    trajectories stream with O(grid) memory.

    Args:
        frames: Iterable of Frame (e.g. from ``iter_extxyz``).
        grid_shape: (nx, ny, nz) histogram resolution.
        species: Chemical symbol to count (default "Li").
        smoothing_width: Gaussian smoothing width in the trajectory's length
            unit; the default 0.4 (≈0.4 Å for Å trajectories) is comparable
            to thermal Li displacement amplitudes — wide enough to kill
            voxel shot noise, narrow enough to preserve site structure.
            None disables smoothing.

    Returns:
        (rho, cell, n_frames): number density in [length unit]⁻³ on the
        grid, the cell of the first frame (rows = lattice vectors), and the
        number of frames accumulated.
    """
    counts = jnp.zeros(grid_shape)
    cell: Optional[np.ndarray] = None
    mask_cache: Optional[np.ndarray] = None
    symbols_cache: Optional[Tuple[str, ...]] = None
    n_frames = 0

    for frame in frames:
        if cell is None:
            cell = frame.cell
        if frame.symbols != symbols_cache:  # recompute mask only when needed
            symbols_cache = frame.symbols
            mask_cache = np.array([s == species for s in frame.symbols])
        counts = counts + accumulate_density(
            jnp.asarray(frame.positions),
            jnp.asarray(frame.cell),
            grid_shape,
            jnp.asarray(mask_cache),
        )
        n_frames += 1

    if n_frames == 0:
        raise ValueError("Empty trajectory: no frames to accumulate")

    cell_j = jnp.asarray(cell)
    voxel_volume = jnp.abs(jnp.linalg.det(cell_j)) / np.prod(grid_shape)
    rho = counts / (n_frames * voxel_volume)

    if smoothing_width is not None:
        rho = gaussian_smooth_fft(rho, cell_j, smoothing_width)

    return rho, cell_j, n_frames


# ── FFT Gaussian smoothing ───────────────────────────────────────────────────

def _k_squared(
    cell: Float[Array, "3 3"],
    grid_shape: Tuple[int, int, int],
) -> Float[Array, "nx ny nz"]:
    """|k|² on the FFT grid for a (possibly triclinic) periodic cell.

    Reciprocal lattice B = 2π (cell⁻¹)ᵀ (rows are b_i); the wave-vector of
    integer frequency triple m is k = m @ B.
    """
    nx, ny, nz = grid_shape
    B = 2.0 * jnp.pi * jnp.linalg.inv(cell).T
    m1 = jnp.fft.fftfreq(nx) * nx
    m2 = jnp.fft.fftfreq(ny) * ny
    m3 = jnp.fft.fftfreq(nz) * nz
    M1, M2, M3 = jnp.meshgrid(m1, m2, m3, indexing="ij")
    k2 = jnp.zeros(grid_shape)
    for c in range(3):
        kc = M1 * B[0, c] + M2 * B[1, c] + M3 * B[2, c]
        k2 = k2 + kc * kc
    return k2


@jax.jit
def gaussian_smooth_fft(
    field: Float[Array, "nx ny nz"],
    cell: Float[Array, "3 3"],
    width: float,
) -> Float[Array, "nx ny nz"]:
    """Periodic Gaussian smoothing via FFT (mass-conserving).

    Multiplies the spectrum by exp(−k²w²/2), the exact Fourier transform of
    a normalised Gaussian of standard deviation ``width``.  Follows the same
    ``jnp.fft.fftn`` conventions as ``ionax.numerics.convolution``; the k=0
    mode is untouched, so ∫ρ dV is conserved to machine precision.

    Args:
        field: Real 3D field on the periodic cell grid.
        cell: Lattice vectors as rows (3, 3), same length unit as width.
        width: Gaussian standard deviation.  Physically motivated choice for
               MLIP-MD Li densities: 0.3–0.5 Å (≈ Li thermal amplitude).
    """
    k2 = _k_squared(jnp.asarray(cell), field.shape)
    field_fft = jnp.fft.fftn(field)
    return jnp.real(jnp.fft.ifftn(field_fft * jnp.exp(-0.5 * k2 * width**2)))
