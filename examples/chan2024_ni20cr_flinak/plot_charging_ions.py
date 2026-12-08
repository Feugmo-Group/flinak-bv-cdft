"""Single-ion density profiles during the charging of the FLiNaK double layer (step 0 -> +0.50 V, eps = 2).

Data: results/bvddft/chan2024/edl_charging/edl_charging_eps2_U+0.50.npz (written by edl_charging_map.py).
Run from the repository root: python examples/chan2024_ni20cr_flinak/plot_charging_ions.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
d = np.load(ROOT / "results/bvddft/chan2024/edl_charging/edl_charging_eps2_U+0.50.npz", allow_pickle=True)
t, z, rho, rb = d["t"], d["z"], d["rho"], d["rho_b"]
names = [str(n) for n in d["names"]]
sel = z <= 1.5
t_pick = [1e-12, 1e-11, 1e-10, float(t[-1])]
idx = [int(np.argmin(np.abs(np.log(t) - np.log(tp)))) for tp in t_pick]
labels = ["1 ps", "10 ps", "100 ps", "1 ns"]
tex = {"Li+": "Li$^+$", "Na+": "Na$^+$", "K+": "K$^+$", "F-": "F$^-$"}
col = {"Li+": "#2a78d6", "Na+": "#eb6834", "K+": "#1f9d6b", "F-": "#8e44ad"}

fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.6), dpi=200, sharey=True)
for ax, group in zip(axes, (("F-", "K+"), ("Li+", "Na+"))):
    for name in group:
        i = names.index(name)
        for k, ti in enumerate(idx):
            ax.plot(z[sel], rho[ti, i, sel] / rb[i], color=col[name], alpha=0.25 + 0.75 * k / (len(idx) - 1), lw=1.3,
                    label=tex[name] if k == len(idx) - 1 else None)
    ax.axhline(1, color="#d9d8d3", lw=0.8, zorder=0)
    ax.set_yscale("symlog", linthresh=0.1)
    ax.set_xlabel("distance from the electrode $z$ (nm)", fontsize=9)
    ax.legend(fontsize=8, frameon=False, loc="upper right")
    ax.tick_params(labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel(r"$\rho_i/\rho_{i,\mathrm{bulk}}$", fontsize=9)
axes[0].set_title("a  F$^-$ and K$^+$", fontsize=9, loc="left")
axes[1].set_title("b  Li$^+$ and Na$^+$", fontsize=9, loc="left")
fig.text(0.5, 0.005, "light to dark: 1 ps, 10 ps, 100 ps, 1 ns after the step", ha="center", fontsize=8, color="#52514e")
fig.tight_layout(rect=(0, 0.04, 1, 1))
out = ROOT / "results/bvddft/figures_jes"
for ext in ("pdf", "png"):
    fig.savefig(out / f"fig_edl_charging_ions.{ext}", dpi=200)
print("->", out / "fig_edl_charging_ions.pdf")
