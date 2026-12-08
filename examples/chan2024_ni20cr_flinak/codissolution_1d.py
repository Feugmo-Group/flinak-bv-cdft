"""Ni20Cr at +2.10 ... +2.75 V: selective dealloying vs co-dissolution (plan P3.5, 1D).

Chan 2024 has no current transients above +2.10 V, only morphology: at
+2.75 V the surface is smooth, which the authors attribute to mass-transport
controlled co-dissolution under a K-Cr-Ni-F salt film. This script runs the
Ni20Cr model fitted on the +1.75/+2.10 V holds (`fit_ni20cr.py`, no-EDL closure)
from +1.75 to +2.75 V for 10 ks (the first three are the fitted/blind holds) and reports:
  * the charge and the dealloying-front depth,
  * the Cr mole fraction of the dissolved metal, x_Cr = n_Cr / (n_Cr + n_Ni):
    x_Cr >> 0.2 (the alloy's Cr content) is selective dealloying, x_Cr <= 0.2 is
    co-dissolution (Ni leaves at least as fast as the alloy composition allows),
  * whether the late current is transport-limited: the exponent of i ~ t^p over
    1-10 ks (p = -1/2 for diffusion-limited dissolution).
Qualitative only: the Ni20Cr cell carries no salt film (P2.6), so the absolute
current above +2.1 V is an upper bound.

  python examples/chan2024_ni20cr_flinak/codissolution_1d.py
"""

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import matplotlib  # noqa: E402
import numpy as np  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

jax.config.update("jax_enable_x64", True)

import fit_ni20cr as N  # noqa: E402
from ionax.bvddft.cell1d import Hold  # noqa: E402

FARADAY = 96485.33212
POTENTIALS = (1.75, 1.90, 2.10, 2.30, 2.50, 2.75)


def main():
    out = ROOT / "results/bvddft/chan2024/codissolution"
    out.mkdir(parents=True, exist_ok=True)
    p = json.load(open(ROOT / "results/bvddft/chan2024/ni20cr/ni20cr_none.json"))["params"]
    kin = json.load(open(ROOT / "results/bvddft/chan2024/pure_cr_lsv/fit_none_lumped3_concentration.json"))["params"]
    x = jnp.asarray([p[n] for n in N.NAMES])
    cell = N.build(x, kin, {}, None, "none")
    ts = jnp.concatenate([jnp.zeros(1), jnp.geomspace(1e-3, 1e4, 300)])
    rows = {}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    colours = ["#7f7f7f", "#9467bd", "#2a78d6", "#1baf7a", "#eda100", "#d62728"]
    for E, col in zip(POTENTIALS, colours):
        t0 = time.time()
        res = cell.simulate(Hold(jnp.asarray(E)), 1e4, ts, rtol=1e-5, atol=1e-8, throw=False,
                            solver="kvaerno3")
        t, i, irx = np.asarray(res.t), np.asarray(res.i), np.asarray(res.i_rx)
        if not np.all(np.isfinite(i)):
            rows[f"{E:.2f}"] = {"converged": False}
            print(f"{E:+.2f} V: no solution", flush=True)
            continue
        i_front = i - irx.sum(axis=1)                   # percolation-front Cr current
        Q = lambda y: float(np.trapezoid(y, t))
        n_cr = (Q(irx[:, 0]) + Q(i_front)) / (3 * FARADAY)
        n_ni = Q(irx[:, 1]) / (2 * FARADAY)
        late = (t >= 1e3) & (t <= 1e4)
        slope = float(np.polyfit(np.log(t[late]), np.log(np.abs(i[late])), 1)[0])
        rows[f"{E:.2f}"] = {"converged": True, "Q_10ks_C_cm2": Q(i), "front_depth_um": float(res.h[-1] * 1e4),
                            "n_Cr_mol_cm2": n_cr, "n_Ni_mol_cm2": n_ni, "x_Cr_dissolved": n_cr / (n_cr + n_ni),
                            "late_current_exponent": slope, "i_10ks_A_cm2": float(i[-1]),
                            "time_s": time.time() - t0}
        r = rows[f"{E:.2f}"]
        m = t > 0
        axes[0].loglog(t[m], i[m], "-", color=col, label=f"total, {E:+.2f} V")
        axes[0].loglog(t[m], np.maximum(i_front[m] + irx[m, 0], 1e-12), "--", color=col, lw=1)
        print(f"{E:+.2f} V: Q {r['Q_10ks_C_cm2']:.3g} C/cm2, front {r['front_depth_um']:.3g} um, "
              f"x_Cr(dissolved) {r['x_Cr_dissolved']:.3f} (alloy 0.20), i ~ t^{slope:.2f} over 1-10 ks "
              f"({r['time_s']:.0f} s)", flush=True)
    ok = [k for k in rows if rows[k].get("converged")]
    axes[0].set_xlabel("t (s)"); axes[0].set_ylabel("i (A cm⁻²)")
    axes[0].set_title("Ni20Cr holds: total (solid) and Cr (dashed);\nabove E_crit the Cr curves coincide (supply- and pore-limited)", fontsize=8)
    axes[0].legend(fontsize=7)
    Es = [float(k) for k in ok]
    axes[1].plot(Es, [rows[k]["x_Cr_dissolved"] for k in ok], "o-", color="#2a78d6", label="model, 10 ks")
    axes[1].plot([1.75, 1.90, 2.10], [0.28, 0.19, 0.05], "s", color="#52514e",
                 label="Chan 2024 (charge + Table II depth)")
    axes[1].axhline(0.20, color="#52514e", ls=":", lw=1); axes[1].text(2.5, 0.21, "alloy (0.20)", fontsize=7)
    axes[1].set_xlabel("E (V vs K⁺/K)"); axes[1].set_ylabel("Cr fraction of dissolved metal")
    axes[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "codissolution.png", dpi=140)
    rows["reading"] = ("x_Cr >> 0.2: selective dealloying; x_Cr <= 0.2: co-dissolution. Chan 2024: "
                       "dealloyed porous layer at +1.75-2.10 V, smooth surface at +2.75 V.")
    with open(out / "codissolution.json", "w") as f:
        json.dump(rows, f, indent=2)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
