"""Time derivative of the density maps from edl_charging_map.py (total, charge, electrode charge)."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import SymLogNorm

ROOT = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="eps2_U+0.50")
    ap.add_argument("--zmax", type=float, default=2.5)
    ap.add_argument("--dir", default=str(ROOT / "results/bvddft/chan2024/edl_charging"))
    a = ap.parse_args()
    d = Path(a.dir)
    f = np.load(d / f"edl_charging_{a.tag}.npz")
    t, z, rho, Z, rb = f["t"], f["z"], f["rho"], f["Z"], f["rho_b"]
    sel = z <= a.zmax
    tot = rho.sum(axis=1) / rb.sum()
    chg = np.einsum("s,tsn->tn", Z, rho)
    dtot = np.gradient(tot, t, axis=0)
    dchg = np.gradient(chg, t, axis=0)
    sig = np.array(json.load(open(d / "sigma_t.json"))["sigma_C_m2"])
    dsig = np.gradient(sig, t)

    fig, axes = plt.subplots(2, 2, figsize=(9.5, 7.2))
    for ax, q, ttl in ((axes[0, 0], dtot, r"$\partial_t\sum_i\rho_i/\sum_i\rho_{i,b}$ (s$^{-1}$)"),
                       (axes[0, 1], dchg, r"$\partial_t\sum_i Z_i\rho_i$ (e nm$^{-3}$ s$^{-1}$)")):
        v = np.max(np.abs(q[:, sel]))
        m = ax.pcolormesh(z[sel], t, q[:, sel], shading="auto", cmap="RdBu_r",
                          norm=SymLogNorm(linthresh=v / 1e4, vmin=-v, vmax=v))
        ax.set_yscale("log"); ax.set_xlabel("distance from the electrode (nm)"); ax.set_ylabel("time (s)")
        ax.set_title(ttl, fontsize=9)
        fig.colorbar(m, ax=ax)
    ax = axes[1, 0]
    ax.semilogx(t, sig, "k-")
    ax.set_xlabel("time (s)"); ax.set_ylabel(r"electrode charge (C m$^{-2}$)")
    ax.set_title("electrode charge", fontsize=9)
    ax = axes[1, 1]
    ax.semilogx(t, dsig, "C3-")
    ax.set_xlabel("time (s)"); ax.set_ylabel(r"$d\sigma/dt$ (C m$^{-2}$ s$^{-1}$)")
    ax.set_yscale("symlog", linthresh=abs(dsig).max() / 1e3)
    ax.set_title("charging current density", fontsize=9)
    fig.suptitle("Rate of change of the double-layer density after the potential step (%s)" % a.tag, fontsize=10)
    fig.tight_layout()
    fig.savefig(d / f"edl_charging_rate_{a.tag}.png", dpi=150)
    fig.savefig(d / f"edl_charging_rate_{a.tag}.pdf")


if __name__ == "__main__":
    main()
