"""Boundary-width convergence of the bicrystal model (referee item 9).

bicrystal_3d.py represents the boundary by one cell of width dx = 0.1 um with
D_GB/D_lat up to 1e4, but the physical boundary is about 1 nm wide. The flux
capacity of a fast path is D_GB x width, so a cell of width dx stands for the
measured ratio 1.1e4 (Chan 2024) of a boundary of width w = 1 nm when

    D_cell / D_lat = 1 + (1.1e4 - 1) w / dx.

This script refines dx (0.1 um down to 12.5 nm, Lx = 4 um) with that rescaling and
reports the depletion depth along the boundary, the surface-rate ratio and the
mean current after 10 ks at +1.75 V, to show convergence toward the 1 nm boundary.

  python examples/chan2024_ni20cr_flinak/bicrystal_width_convergence.py

The curves of every refinement (surface activity, Cr profile along the boundary and in the grain,
depletion map) are saved to bicrystal_width_convergence_curves.npz for Fig. 7 (make_figures.py).
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

jax.config.update("jax_enable_x64", True)

from ionax.bvddft.microstructure import bicrystal  # noqa: E402
from ionax.bvddft.transport3d import AlloySlab, integrate, slab  # noqa: E402

C0, DLAT, FARADAY = 0.029, 8.71e-15, 96485.33212
T_END, RATIO, W_PHYS = 1e4, 1.1e4, 1e-7     # 1 nm in cm


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nx", type=int, nargs="+", default=[40, 80, 160, 320], help="cells across the 4 um slab")
    ap.add_argument("--out", default=str(ROOT / "results/bvddft/chan2024/bicrystal"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rate = lambda theta, t: 1e-2 * C0 * theta
    rows, curves = {}, {}
    for nx in a.nx:
        t0 = time.time()
        s = slab(Lx=4e-4, nx=nx, Ly=1e-2, dy0=1e-8, growth=1.12, nz=2)
        dx = float(s.dx)
        ratio_eff = 1.0 + (RATIO - 1.0) * W_PHYS / dx
        y = np.asarray(s.y)
        g = bicrystal(nx, 2, s.y.shape[0], width_cells=1)
        D = DLAT * (1.0 + (ratio_eff - 1.0) * g)
        res = integrate(AlloySlab(slab=s, D=jnp.asarray(D), c0=jnp.asarray(C0)), rate, T_END, n_steps=120)
        c = res.c
        gb, grain = nx // 2, 2
        d_gb = float(np.interp(0.5 * C0, c[gb, 0, :], y)) * 1e4
        d_in = float(np.interp(0.5 * C0, c[grain, 0, :], y)) * 1e4
        th = res.theta[-1][:, 0]
        curves.update({f"x_um_{nx}": np.arange(nx) * dx * 1e4, f"theta_{nx}": np.asarray(th), "y_um": y * 1e4,
                       f"c_gb_{nx}": np.asarray(c[gb, 0, :]) / C0, f"c_grain_{nx}": np.asarray(c[grain, 0, :]) / C0,
                       f"c_field_{nx}": np.asarray(c[:, 0, :]) / C0, f"dx_nm_{nx}": dx * 1e7,
                       f"ratio_eff_{nx}": ratio_eff})
        rows[f"{nx}"] = {"dx_nm": dx * 1e7, "ratio_eff": ratio_eff, "depletion_depth_gb_um": d_gb,
                         "depletion_depth_grain_um": d_in,
                         "surface_rate_gb_over_grain": float(th[gb] / max(th[grain], 1e-300)),
                         "mean_current_10ks_A_cm2": float(3 * FARADAY * res.rate_mean[-1]),
                         "time_s": time.time() - t0}
        print(f"nx = {nx:3d} (dx = {dx * 1e7:6.1f} nm, D_cell/D_lat = {ratio_eff:7.1f}): depth GB {d_gb:.3f} um, "
              f"grain {d_in:.3f} um, GB/grain rate {rows[f'{nx}']['surface_rate_gb_over_grain']:.3g}, "
              f"i_mean {rows[f'{nx}']['mean_current_10ks_A_cm2']:.4g} A/cm2 ({time.time() - t0:.0f} s)",
              flush=True)
    np.savez(out / "bicrystal_width_convergence_curves.npz", **curves)
    with open(out / "bicrystal_width_convergence.json", "w") as f:
        json.dump(rows, f, indent=2)
    print(f"-> {out / 'bicrystal_width_convergence.json'}")


if __name__ == "__main__":
    main()
