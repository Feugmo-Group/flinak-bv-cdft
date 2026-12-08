"""Bicrystal at +1.75 V: grain-boundary Cr transport and intergranular depletion (plan P3.3).

A Ni20Cr slab around one grain boundary (columnar, normal to x), periodic in
x and z, depth y. Cr leaves the surface at the supply-limited rate (fast
kinetics: the early Chan 2024 +1.75 V current is the solid-side Cottrell
current, P2.4). Sweep D_GB / D_lat = 1, 1e2, 1e3, 1e4 (Chan 2024: D_GB =
9.55e-11, D_lat = 8.71e-15 cm2/s, ratio 1.1e4) and report after 10 ks:
  * Cr-depletion depth (c = c0/2) along the boundary vs in the grain,
  * the local surface current enhancement at the boundary,
compared with the measured dealloyed-layer thickness at +1.75 V (0.81 um,
Table II) and the grain size (351 um: boundaries are a small area fraction).

  python examples/chan2024_ni20cr_flinak/bicrystal_3d.py
"""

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
import matplotlib  # noqa: E402
import numpy as np  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

jax.config.update("jax_enable_x64", True)

from ionax.bvddft.microstructure import bicrystal  # noqa: E402
from ionax.bvddft.transport3d import AlloySlab, integrate, slab  # noqa: E402

C0, DLAT, FARADAY = 0.029, 8.71e-15, 96485.33212
T_END = 1e4


def main():
    out = ROOT / "results/bvddft/chan2024/bicrystal"
    out.mkdir(parents=True, exist_ok=True)
    nx = 40
    s = slab(Lx=4e-4, nx=nx, Ly=1e-2, dy0=1e-8, growth=1.12, nz=2)    # 4 um wide, 100 um deep
    y = np.asarray(s.y)
    rate = lambda theta, t: 1e-2 * C0 * theta                        # supply-limited
    rows = {}
    curves = {"x_um": np.arange(nx) * s.dx * 1e4, "y_um": y * 1e4}   # make_figures.py, Fig 7
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ratio in (1.0, 1e2, 1e3, 1e4):
        t0 = time.time()
        g = bicrystal(nx, 2, s.y.shape[0], width_cells=1)
        D = DLAT * (1.0 + (ratio - 1.0) * g)
        res = integrate(AlloySlab(slab=s, D=jnp.asarray(D), c0=jnp.asarray(C0)), rate, T_END, n_steps=120)
        c = res.c
        gb, grain = nx // 2, 2
        d_gb = float(np.interp(0.5 * C0, c[gb, 0, :], y)) * 1e4
        d_in = float(np.interp(0.5 * C0, c[grain, 0, :], y)) * 1e4
        th = res.theta[-1][:, 0]
        # local surface rate ratio GB / grain at 10 ks (rate ~ theta for supply-limited kinetics)
        enh = float(th[gb] / max(th[grain], 1e-300))
        rows[f"{ratio:g}"] = {"depletion_depth_gb_um": d_gb, "depletion_depth_grain_um": d_in,
                              "surface_rate_gb_over_grain": enh,
                              "mean_current_10ks_A_cm2": float(3 * FARADAY * res.rate_mean[-1]),
                              "mass_check_rel": float(abs(res.inventory_loss[-1] - res.removed[-1])
                                                      / res.removed[-1]),
                              "time_s": time.time() - t0}
        print(f"D_GB/D_lat = {ratio:g}: depletion depth GB {d_gb:.3g} um, grain {d_in:.3g} um; "
              f"surface rate GB/grain {enh:.3g}; mass check {rows[f'{ratio:g}']['mass_check_rel']:.1e} "
              f"({time.time() - t0:.0f} s)", flush=True)
        curves[f"theta_{ratio:g}"] = th
        curves[f"c_gb_{ratio:g}"], curves[f"c_grain_{ratio:g}"] = c[gb, 0, :] / C0, c[grain, 0, :] / C0
        if ratio == 1e4:
            curves["c_field_1e4"] = c[:, 0, :] / C0
        axes[0].semilogy(np.arange(nx) * s.dx * 1e4, np.maximum(th, 1e-12), label=f"{ratio:g}")
        if ratio == 1e4:
            im = axes[1].imshow(c[:, 0, :60].T / C0, origin="upper", aspect="auto",
                                extent=[0, nx * s.dx * 1e4, y[59] * 1e4, 0], cmap="viridis")
            fig.colorbar(im, ax=axes[1], label="c_Cr / c0")
    axes[0].set_xlabel("x (um)"); axes[0].set_ylabel("surface Cr activity theta at 10 ks")
    axes[0].legend(title="D_GB/D_lat", fontsize=7)
    axes[1].set_xlabel("x (um)"); axes[1].set_ylabel("depth (um)")
    axes[1].set_title("Cr depletion, D_GB/D_lat = 1e4, 10 ks")
    fig.tight_layout(); fig.savefig(out / "bicrystal_1p75V.png", dpi=140)
    rows["data"] = {"dealloyed_layer_1p75V_um": 0.81, "grain_size_um": 351}
    np.savez(out / "bicrystal_1p75V_curves.npz", **curves)
    with open(out / "bicrystal_1p75V.json", "w") as f:
        json.dump(rows, f, indent=2)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
