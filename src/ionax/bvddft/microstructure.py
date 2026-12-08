"""Grain-boundary indicator fields for the 3D alloy slab (plan P3.2).

g = 1 on grain-boundary cells and 0 inside grains, on the (nx, nz, ny) slab
grid with columnar grains (boundaries run along the depth y, as in a
cross-section of a rolled plate). ``bicrystal`` is one boundary plane;
``voronoi`` is a periodic 2D Voronoi tessellation extruded along y.
"""

import numpy as np


def bicrystal(nx, nz, ny, width_cells=1, position=None):
    """One boundary plane normal to x at ``position`` (default the middle)."""
    g = np.zeros((nx, nz, ny))
    i0 = nx // 2 if position is None else position
    g[i0:i0 + width_cells, :, :] = 1.0
    return g


def voronoi(nx, nz, ny, n_grains, seed=0):
    """Periodic Voronoi grains in (x, z); a cell is a boundary if a lateral neighbour
    belongs to another grain. Returns (g, grain_id)."""
    rng = np.random.default_rng(seed)
    pts = rng.uniform(0, 1, (n_grains, 2)) * [nx, nz]
    X, Z = np.meshgrid(np.arange(nx) + 0.5, np.arange(nz) + 0.5, indexing="ij")
    best = np.full((nx, nz), np.inf)
    gid = np.zeros((nx, nz), int)
    for k, (px, pz) in enumerate(pts):
        dx = np.abs(X - px); dx = np.minimum(dx, nx - dx)
        dz = np.abs(Z - pz); dz = np.minimum(dz, nz - dz)
        d = dx**2 + dz**2
        closer = d < best
        best[closer], gid[closer] = d[closer], k
    edge = np.zeros((nx, nz), bool)
    for ax in (0, 1):
        edge |= gid != np.roll(gid, 1, ax)
    g2 = edge.astype(float)
    return np.repeat(g2[:, :, None], ny, axis=2), gid
