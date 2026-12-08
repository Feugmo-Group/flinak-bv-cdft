"""Voronoi polycrystal at +1.75 V: grain-boundary fraction vs Cr supply and grooving (plan P3.4, reduced).

Columnar Voronoi grains (periodic in x, z; boundaries along the depth y) in a
Ni20Cr slab with D_GB/D_lat = 1.1e4 (Chan 2024). Cr leaves the surface at the
supply-limited rate (as at +1.75 V, P2.4). For several grain counts, the
boundary area fraction f_GB changes; reported after 10 ks:
  * the area-mean dissolution current i(t) and its enhancement over a single
    crystal: the part of the current carried by boundary fast paths,
  * the dealloyed-depth field w(x, z) with Ni surface smoothing (morphology3d):
    groove depth along boundaries vs grain interiors.
The real grain size (351 um) is much larger than this domain, so f_GB here is
inflated. The script reports the enhancement per unit f_GB so the result can be
scaled to the real microstructure (f_GB ~ w_GB / d ~ 1e-7 cm / 3.5e-2 cm).
The full-size polycrystal with ligament phase field (Rorqual) is the follow-up
paper.

  python examples/chan2024_ni20cr_flinak/polycrystal_3d.py
  python examples/chan2024_ni20cr_flinak/polycrystal_3d.py --potentials 1.75 2.10 2.30

With --potentials the surface rate is the fitted lumped Cr -> Cr3+ kinetics
(concentration form, plain-BV pure-Cr fit) at each potential instead of the
fixed supply-limited rate, for a single crystal and a 12-grain polycrystal.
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
import matplotlib  # noqa: E402
import numpy as np  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

jax.config.update("jax_enable_x64", True)

from ionax.bvddft.microstructure import voronoi  # noqa: E402
from ionax.bvddft.morphology3d import evolve_depth  # noqa: E402
from ionax.bvddft.transport3d import AlloySlab, integrate, slab  # noqa: E402

C0, DLAT, RATIO, FARADAY, C_DEP = 0.029, 8.71e-15, 1.1e4, 96485.33212, 0.034
K_CAP = 1.0     # mol cm^-2 s^-1 per unit theta: >> supply, still resolvable in f64


def cr_rate_constant(E):
    """Anodic Cr -> Cr3+ rate per unit surface activity [mol cm^-2 s^-1] at potential E
    (V vs K+/K), from the plain-BV pure-Cr fit in the concentration form."""
    p = json.load(open(ROOT / "results/bvddft/chan2024/pure_cr_lsv/fit_none_lumped3_concentration.json"))["params"]
    f = 1.0 / 0.07524
    return 10.0 ** p["log10_k1"] * np.exp((1.0 - p["alpha1"]) * 3.0 * f * (E - p["E0_1"]))


def run(nx, n_grains, seed, t_end, n_steps, k_theta=None):
    s = slab(Lx=2e-4, nx=nx, Ly=5e-3, dy0=1e-8, growth=1.15)
    ny = s.y.shape[0]
    if n_grains == 1:
        g, gid = np.zeros((nx, nx, ny)), np.zeros((nx, nx), int)
    else:
        g, gid = voronoi(nx, nx, ny, n_grains, seed)
    D = DLAT * (1.0 + (RATIO - 1.0) * g)
    k = 1e-2 * C0 if k_theta is None else k_theta
    # theta >= 0: at k ~ 1e16 (+2.30 V) a round-off undershoot of 1e-16 in theta would
    # otherwise become a rate of order -1 mol cm^-2 s^-1 in single cells
    rate = lambda theta, t: k * jnp.maximum(theta, 0.0)
    res = integrate(AlloySlab(slab=s, D=jnp.asarray(D), c0=jnp.asarray(C0)), rate, t_end, n_steps=n_steps)
    rates = k * np.maximum(res.theta, 0.0)
    # res.theta[0] is the initial theta = 1 at t = 0, before any supply limitation;
    # with fast kinetics k * 1 is not a rate that ever acts, so use the first step
    rates[0] = rates[1]                                 # (T, nx, nz) local rates
    w = evolve_depth(res.t, rates, s.dx, C_DEP, M_s=1e-13)
    return s, g[:, :, 0], gid, res, w


def potentials(Es):
    """Stage I polycrystal with the fitted Cr kinetics at each potential (plan P3.4)."""
    out = ROOT / "results/bvddft/chan2024/polycrystal"
    rows = {}
    for E in Es:
        k_fit = float(cr_rate_constant(E))
        # The fitted k (4e7 at +1.75 V, 3e16 at +2.30 V) exceeds the solid-state supply
        # (~1e-11 mol cm^-2 s^-1) by 1e18-1e27, so theta ~ 1e-19-1e-28: below what f64
        # resolves next to c0, and k * theta becomes round-off (mass check fails at
        # +2.30 V). The rate is supply-limited for any k >> supply, so k is capped at
        # K_CAP, where theta ~ 1e-11 is resolved and the current is unchanged.
        k = min(k_fit, K_CAP)
        row = {"k_fit_mol_cm2_s": k_fit, "k_used_mol_cm2_s": k}
        for n_grains in (1, 12):
            t0 = time.time()
            s, g2, gid, res, w = run(32, n_grains, 1, 1e4, 100, k_theta=k)
            i_mean = 3 * FARADAY * res.rate_mean
            gb = g2 > 0.5
            row[str(n_grains)] = {"i_mean_10ks_A_cm2": float(i_mean[-1]),
                                  "dealloyed_depth_mean_um": float(w[-1].mean() * 1e4),
                                  "groove_depth_ratio_GB_over_grain": float(w[-1][gb].mean() / w[-1][~gb].mean())
                                  if gb.any() else 1.0,
                                  "theta_surface_mean": float(res.theta[-1].mean()),
                                  "mass_check_rel": float(abs(res.inventory_loss[-1] - res.removed[-1]) / res.removed[-1])}
            print(f"E {E:+.2f} V (k_fit = {k_fit:.2e}, used {k:.2e}): {n_grains:2d} grains i(10 ks) {i_mean[-1]:.4e} A/cm2, depth "
                  f"{w[-1].mean() * 1e4:.3g} um, theta {res.theta[-1].mean():.2e} ({time.time() - t0:.0f} s)", flush=True)
        row["enhancement_12_over_1"] = row["12"]["i_mean_10ks_A_cm2"] / row["1"]["i_mean_10ks_A_cm2"]
        rows[f"{E:.2f}"] = row
    with open(out / "polycrystal_potentials.json", "w") as f:
        json.dump(rows, f, indent=2)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    Es = list(rows)
    xs = np.arange(len(Es))
    for k, (ng, col) in enumerate((("1", "#7f7f7f"), ("12", "#2a78d6"))):
        axes[0].bar(xs + (k - 0.5) * 0.35, [rows[e][ng]["i_mean_10ks_A_cm2"] for e in Es], 0.35, color=col,
                    label=f"{ng} grain{'s' if ng != '1' else ''}")
        axes[1].bar(xs + (k - 0.5) * 0.35, [rows[e][ng]["dealloyed_depth_mean_um"] for e in Es], 0.35, color=col)
    for ax, lab in zip(axes, ("mean i at 10 ks (A cm⁻²)", "mean Cr-removed depth (µm)")):
        ax.set_xticks(xs); ax.set_xticklabels([f"+{e} V" for e in Es]); ax.set_yscale("log"); ax.set_ylabel(lab)
    axes[0].legend(fontsize=7)
    fig.suptitle("Stage I polycrystal (D_GB/D_lat = 1.1e4), fitted Cr kinetics: no potential dependence", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "polycrystal_potentials.png", dpi=140)
    print(f"-> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--potentials", nargs="+", type=float, default=None)
    a = ap.parse_args()
    out = ROOT / "results/bvddft/chan2024/polycrystal"
    out.mkdir(parents=True, exist_ok=True)
    if a.potentials:
        return potentials(a.potentials)
    nx, t_end = 32, 1e4
    rows = {}
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    base = None
    for n_grains in (1, 4, 12, 32):
        t0 = time.time()
        s, g2, gid, res, w = run(nx, n_grains, 1, t_end, 100)
        i_mean = 3 * FARADAY * res.rate_mean
        f_gb = float(g2.mean())
        if n_grains == 1:
            base = i_mean
        enh = float(i_mean[-1] / base[-1])
        wl = w[-1]
        gb_mask = g2 > 0.5
        groove = float(wl[gb_mask].mean() / wl[~gb_mask].mean()) if gb_mask.any() else 1.0
        rows[str(n_grains)] = {"f_GB": f_gb, "i_mean_10ks_A_cm2": float(i_mean[-1]),
                               "enhancement_over_single_crystal": enh,
                               "enhancement_minus1_per_fGB": (enh - 1.0) / f_gb if f_gb > 0 else None,
                               "groove_depth_ratio_GB_over_grain": groove,
                               "dealloyed_depth_mean_um": float(wl.mean() * 1e4),
                               "mass_check_rel": float(abs(res.inventory_loss[-1] - res.removed[-1]) / res.removed[-1]),
                               "time_s": time.time() - t0}
        print(f"grains {n_grains:3d}: f_GB {f_gb:.3f}; i(10 ks) {i_mean[-1]:.3e} A/cm2 (x{enh:.3g}); "
              f"groove ratio {groove:.3g}; mean depth {wl.mean() * 1e4:.3g} um ({time.time() - t0:.0f} s)", flush=True)
        axes[0].loglog(res.t[1:], i_mean[1:], label=f"{n_grains} grains (f_GB {f_gb:.2f})")
        if n_grains == 12:
            im = axes[1].imshow(wl.T * 1e4, origin="lower", cmap="magma")
            fig.colorbar(im, ax=axes[1], label="dealloyed depth at 10 ks (um)")
            axes[2].imshow(gid.T, origin="lower", cmap="tab20")
    axes[0].set_xlabel("t (s)"); axes[0].set_ylabel("mean i (A/cm²)"); axes[0].legend(fontsize=7)
    axes[1].set_title("12 grains: dealloyed depth w(x, z)"); axes[2].set_title("grain map")
    fig.tight_layout(); fig.savefig(out / "polycrystal_1p75V.png", dpi=130)
    fgb_real = 1e-7 / 3.51e-2
    k = rows["32"]["enhancement_minus1_per_fGB"]
    rows["scaled_to_real_grain_size"] = {"f_GB_real": fgb_real, "enhancement_real": 1.0 + k * fgb_real}
    with open(out / "polycrystal_1p75V.json", "w") as f:
        json.dump(rows, f, indent=2)
    print(f"scaled to the real grain size (f_GB ~ {fgb_real:.1e}): enhancement ~ {1 + k * fgb_real:.6f}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
