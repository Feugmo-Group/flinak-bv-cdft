"""Figure of the FLiNaK ion density profiles above the Ni20Cr(100) surface from the ReaxFF runs.

Panels (a) and (b): the two replicas at 873 and 1073 K (line: mean; band: range of the two runs, since
two runs of 100 ps do not support error bars). Panel (c), if the background-profile files are given: the
cDFT density profiles of the same four ions at the potential where the model electrode charge vanishes
(epsilon = 2 and 5), from background_profiles.py --mode profiles. The planes are not the same: the cDFT
wall is a hard plane at z = 0, the MD surface plane is the outermost metal atoms.

  python plot_interface.py <md/ni20cr_if> <out.pdf> [profiles_ddft_eps2.npz profiles_ddft_eps5.npz]
"""

import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

root, out = Path(sys.argv[1]), sys.argv[2]
bg = [Path(p) for p in sys.argv[3:5]]
names = {"3": "F$^-$", "4": "Li$^+$", "5": "Na$^+$", "6": "K$^+$"}
colors = {"3": "#2a78d6", "4": "#eb6834", "5": "#1baf7a", "6": "#8a5cc2"}
ncol = 3 if len(bg) == 2 else 2
fig, axes = plt.subplots(1, ncol, figsize=(3.3 * ncol, 2.9))
for ax, T, title in zip(axes[:2], ("T873", "T1073"), ("(a) ReaxFF, 600 °C", "(b) ReaxFF, 800 °C")):
    dirs = [f"{T}_s{s}" for s in (1, 2)] + ([f"L1073_s{s}" for s in (3, 4, 5, 6)] if T == "T1073" else [])
    d = [json.load(open(root / f"{x}/interface.json")) for x in dirs]
    z = np.array(d[0]["centres_A"]) / 10
    for t, n in names.items():
        runs = np.array([np.array(x["density_nm3"][t]) / np.mean(x["density_nm3"][t][-8:]) for x in d])
        if len(runs) > 2:   # six runs: standard error of the mean; two runs: range
            se = runs.std(0, ddof=1) / np.sqrt(len(runs))
            ax.fill_between(z, runs.mean(0) - se, runs.mean(0) + se, color=colors[t], alpha=0.22, lw=0)
        else:
            ax.fill_between(z, runs.min(0), runs.max(0), color=colors[t], alpha=0.22, lw=0)
        ax.plot(z, runs.mean(0), label=n, lw=1.2, color=colors[t])
    ax.axhline(1, color="0.7", lw=0.6)
    ax.set_xlim(0, 1.2)
    ax.set_ylim(0, 3.0)
    ax.set_xlabel("distance from the surface plane (nm)")
    ax.set_title(title, fontsize=9)
axes[0].set_ylabel("density / bulk density")
axes[0].legend(fontsize=7, frameon=False, ncol=2)
if ncol == 3:
    ax = axes[2]
    ion = {"3": "F-", "4": "Li+", "5": "Na+", "6": "K+"}
    for f, ls, lab, u0 in ((bg[0], "-", r"$\varepsilon = 2$", 0.35), (bg[1], ":", r"$\varepsilon = 5$", 0.15)):
        z0 = np.load(f, allow_pickle=True)
        zz, U = z0["z_nm"], z0["U"]
        k = int(np.argmin(np.abs(U - u0)))
        for t in names:
            j = [str(n) for n in z0["names"]].index(ion[t])
            ax.plot(zz, z0["rho_over_bulk"][k, j], ls, color=colors[t], lw=1.2)
        ax.plot([], [], ls, color="0.3", lw=1.2, label=lab)
    md = [json.load(open(root / f"{x}/interface.json")) for x in ["T1073_s1", "T1073_s2"] + [f"L1073_s{k}" for k in (3, 4, 5, 6)]]
    zm = np.array(md[0]["centres_A"]) / 10
    for t in names:   # ReaxFF 1073 K mean of six runs, for the overlay
        ym = np.mean([np.array(x["density_nm3"][t]) / np.mean(x["density_nm3"][t][-8:]) for x in md], axis=0)
        ax.plot(zm, ym, "--", color=colors[t], lw=0.8, alpha=0.8)
    ax.plot([], [], "--", color="0.3", lw=0.8, label="ReaxFF, 800 °C")
    ax.axhline(1, color="0.7", lw=0.6)
    ax.set_xlim(0, 1.2)
    ax.set_ylim(0, 12)
    ax.set_xlabel("distance from the wall or surface plane (nm)")
    ax.set_title(r"(c) cDFT at $\sigma = 0$", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
fig.tight_layout()
fig.savefig(out)
