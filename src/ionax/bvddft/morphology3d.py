"""Dealloying-front morphology on the grain scale (plan P3.2; height-function model).

The dealloyed-layer depth w(x, z, t) under each surface point grows at the local
Cr removal rate r(x, z, t) (from ``transport3d``), and Ni surface diffusion
smooths it laterally (Mullins-type relaxation):

    dw/dt = r(x, z, t) / c_dep + M_s lap_xz(w),

periodic in x and z. Grain-boundary fast paths give a larger r along the
boundaries and so intergranular grooves; M_s sets how far they spread
laterally. This is the height-function (small-slope) limit of a
dissolution phase field. Resolving the bicontinuous pore/ligament network
itself (full phase field with Ni surface diffusion, P3.4) is left to the
follow-up paper.
"""

import numpy as np


def evolve_depth(t, rates, dx, c_dep, M_s=0.0):
    """Integrate w(x, z, t) along the saved rate history.

    t: (T,) times [s]; rates: (T, nx, nz) local Cr removal rate [mol cm^-2 s^-1];
    dx: lateral spacing [cm]; c_dep: Cr removed per volume [mol/cm^3];
    M_s: lateral smoothing coefficient [cm^2/s]. Returns w (T, nx, nz) [cm].
    Semi-implicit in the smoothing term (spectral, periodic), exact for piecewise-
    constant rates.
    """
    T, nx, nz = rates.shape
    kx = 2 * np.pi * np.fft.fftfreq(nx, d=dx)
    kz = 2 * np.pi * np.fft.fftfreq(nz, d=dx)
    k2 = kx[:, None] ** 2 + kz[None, :] ** 2
    w = np.zeros((T, nx, nz))
    for k in range(1, T):
        dt = t[k] - t[k - 1]
        src = 0.5 * (rates[k] + rates[k - 1]) / c_dep
        wh = np.fft.fft2(w[k - 1] + dt * src)
        w[k] = np.real(np.fft.ifft2(wh / (1.0 + dt * M_s * k2)))
    return w


def groove_metrics(w, gb_index, grain_index):
    """Depth along the boundary, in the grain, and their ratio (last time)."""
    wl = w[-1][:, 0] if w.ndim == 3 else w[:, 0]
    return {"w_gb": float(wl[gb_index]), "w_grain": float(wl[grain_index]),
            "ratio": float(wl[gb_index] / max(wl[grain_index], 1e-300))}
