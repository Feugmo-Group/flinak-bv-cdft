"""1D grids normal to a planar electrode at z = 0, reservoir at z = L.

A grid has a *fine* uniform region [0, z_fine] of spacing dz_fine, where the
nonlocal FMT is evaluated, followed by an optional coarse region where the
local (uniform-limit) FMT is used. A fully uniform grid is the special case
z_fine = L. The composite grid reproduces Liu (2020): 0.01 nm up to 4 nm, a
short geometric ramp, then 1 nm spacing.

Grids are built once with NumPy and stored as JAX arrays.
"""

import equinox as eqx
import jax.numpy as jnp
import numpy as np


class Grid1D(eqx.Module):
    z: jnp.ndarray          # (N,) node positions [nm]
    w: jnp.ndarray          # (N,) trapezoid quadrature weights [nm]
    cl: jnp.ndarray         # (N-2,) nonuniform Laplacian, sub-diagonal
    cd: jnp.ndarray         # (N-2,) diagonal
    cu: jnp.ndarray         # (N-2,) super-diagonal
    z_aux: jnp.ndarray      # (N_aux,) uniform grid for the nonlocal FMT
    blend: jnp.ndarray      # (nf,) 0 = nonlocal FMT, 1 = local FMT
    nf: int = eqx.field(static=True)          # number of fine nodes
    dz_fine: float = eqx.field(static=True)

    @property
    def N(self):
        return self.z.shape[0]

    @property
    def L(self):
        return self.z[-1]


def _composite_nodes(L, dz_fine, z_fine, dz_coarse):
    """Liu (2020) node layout (port of tutorial_yuliu2020.build_grid)."""
    zf = np.arange(0.0, z_fine + dz_fine / 2, dz_fine)
    pts = [zf]
    zc, h = z_fine, dz_fine
    ramp = []
    while h < dz_coarse * 0.999:
        h = min(h * 1.7, dz_coarse)
        zc = zc + h
        if zc >= L - dz_coarse:
            break
        ramp.append(zc)
    if ramp:
        pts.append(np.array(ramp))
        start = ramp[-1]
    else:
        start = z_fine
    pts.append(np.arange(start + dz_coarse, L - dz_coarse / 2, dz_coarse))
    pts.append(np.array([L]))
    z = np.unique(np.round(np.concatenate(pts), 9))
    return z, len(zf)


def _assemble(z, nf, dz_fine, fmt_pad, blend_width):
    N = len(z)
    w = np.zeros(N)
    w[1:-1] = 0.5 * (z[2:] - z[:-2])
    w[0] = 0.5 * (z[1] - z[0])
    w[-1] = 0.5 * (z[-1] - z[-2])

    hm = z[1:-1] - z[:-2]
    hp = z[2:] - z[1:-1]
    cl = 2.0 / (hm * (hm + hp))
    cu = 2.0 / (hp * (hm + hp))
    cd = -2.0 / (hm * hp)

    z_fine_end = z[nf - 1]
    z_aux = np.arange(0.0, z_fine_end + fmt_pad, dz_fine)
    blend = np.clip((z[:nf] - (z_fine_end - blend_width)) / blend_width, 0.0, 1.0)

    f = lambda a: jnp.asarray(a, dtype=jnp.float64)
    return Grid1D(z=f(z), w=f(w), cl=f(cl), cd=f(cd), cu=f(cu),
                  z_aux=f(z_aux), blend=f(blend), nf=int(nf), dz_fine=float(dz_fine))


def composite_grid(L, dz_fine=0.01, z_fine=4.0, dz_coarse=1.0, fmt_pad=None,
                   sigma_max=0.5, blend_width=1.0):
    """Liu (2020) composite grid. z_fine is capped at L/2 as in the tutorial.

    fmt_pad: length of the uniform FMT grid beyond the fine region; defaults to
    sigma_max + 0.5 nm (the tutorial's choice).
    """
    z, nf = _composite_nodes(L, dz_fine, min(z_fine, 0.5 * L), dz_coarse)
    pad = sigma_max + 0.5 if fmt_pad is None else fmt_pad
    return _assemble(z, nf, dz_fine, pad, blend_width)


def geometric_grid(L, dz_fine=0.01, z_fine=2.0, growth=1.1, sigma_max=0.5,
                   blend_width=1.0):
    """Uniform fine region [0, z_fine], then spacings growing by ``growth`` up to L.

    For domains far larger than the double layer (e.g. a mm diffusion layer in a
    melt): 0.01 nm to 5 mm at growth 1.1 adds ~190 nodes. The last interval is
    merged into its neighbour if it would be shorter than half the previous one.
    """
    zf = np.arange(0.0, z_fine + dz_fine / 2, dz_fine)
    pts = list(zf)
    h, z = dz_fine, zf[-1]
    while True:
        h *= growth
        if z + h >= L:
            break
        z += h
        pts.append(z)
    if L - pts[-1] < 0.5 * (pts[-1] - pts[-2]):
        pts.pop()
    pts.append(L)
    z = np.unique(np.round(np.array(pts), 12))
    return _assemble(z, len(zf), dz_fine, sigma_max + 0.5, blend_width)


def uniform_grid(L, dz, sigma_max=0.5, blend_width=1.0):
    """Uniform grid on [0, L]; the whole domain is the fine (nonlocal FMT) region."""
    n = int(round(L / dz))
    z = np.linspace(0.0, L, n + 1)
    return _assemble(z, n + 1, L / n, sigma_max + 0.5, blend_width)
