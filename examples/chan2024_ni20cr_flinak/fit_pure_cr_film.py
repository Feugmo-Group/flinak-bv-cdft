"""Salt-film validation on pure Cr (plan P2.5), per double-layer closure.

1. Take the Cr kinetics and background from the closure's LSV fit
   (fit_pure_cr_lsv.py -> results/.../pure_cr_lsv/fit_<tag>.json).
2. Fit the film parameters (log10 k_p, log10 D_f; porosity fixed at 0.5,
   degenerate with D_f) to the +1.20 V hold (Chan 2023 Fig 4c: film step ~338 s).
3. Predict, without refitting: the +0.95 V hold (Fig 4b, below saturation),
   the +1.80 V 1 ks hold (SI Fig S5), and the full 1 mV/s LSV including the
   post-peak drop and mass-transport branch (Fig 4a, E > 1.0 V).

  python examples/chan2024_ni20cr_flinak/fit_pure_cr_film.py --tag none_lumped3_concentration
"""

import argparse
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

import diffrax  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import optimistix as optx  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

jax.config.update("jax_enable_x64", True)

import fit_pure_cr_lsv as L  # noqa: E402
from ionax.bvddft.cell1d import Film, Hold, Sweep  # noqa: E402
from ionax.bvddft.electrode import InnerEDL  # noqa: E402

D23 = HERE / "data/chan2023"


def read_csv(name):
    lines = [ln for ln in open(D23 / name) if not ln.startswith("#")]
    cols = lines[0].strip().split(",")
    vals = np.array([[float(v) for v in ln.split(",")] for ln in lines[1:] if ln.strip()])
    return {c: vals[:, k] for k, c in enumerate(cols)}


def film_of(xf):
    return Film(ion=1, c_sat=jnp.asarray(5.06e-5), log10_kp=xf[0], log10_Df=xf[1],
                Vm=jnp.asarray(283.28 / 2.66), porosity=jnp.asarray(0.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", default="none_lumped3_concentration")
    ap.add_argument("--maxiter", type=int, default=30)
    a = ap.parse_args()
    out = ROOT / "results/bvddft/chan2024/pure_cr_film"
    out.mkdir(parents=True, exist_ok=True)
    fit = json.load(open(ROOT / "results/bvddft/chan2024/pure_cr_lsv" / f"fit_{a.tag}.json"))
    p = fit["params"]
    closure, mech, form = fit["closure"], fit.get("mech", "lumped3"), fit.get("form", "concentration")

    # rebuild the unconstrained vector from the fitted physical parameters
    inv_alpha = lambda al: (np.log((al - 0.05) / 0.9 / (1 - (al - 0.05) / 0.9)) + 2) / 4
    x = np.array(L.X0, dtype=float)
    x[L.NAMES.index("log10_k1")] = p["log10_k1"]
    x[L.NAMES.index("alpha1")] = inv_alpha(p["alpha1"])
    x[L.NAMES.index("E0_1")] = p["E0_1"]
    for k in ("log10_ic0", "E_c", "log10_ilim"):
        x[L.NAMES.index(k)] = p[k]
    x[L.NAMES.index("b_c")] = np.log(np.expm1(p["b_c"] - 0.01))
    if "E_pzc" in p:
        x[L.NAMES.index("E_pzc")] = p["E_pzc"]
    edl = None
    if closure != "none":
        edl = InnerEDL.from_table(L.load_table(closure, fit["eps"], fit.get("plane", "contact")),
                                  ("Cr2+", "Cr3+"), E_pzc=0.9)
    base = L.build(jnp.asarray(x), edl, closure, mech, form)

    def with_film(xf):
        return type(base)(outer=base.outer, electrode=base.electrode, edl=base.edl,
                          background=base.background, R_s=base.R_s, film=film_of(xf))

    h12 = read_csv("fig4c_hold_1.20V.csv")
    t12, i12 = jnp.asarray(h12["t_s"]), np.asarray(h12["i_A_cm2"])
    t12_end = float(h12["t_s"][-1])
    sel = i12 > 1e-3

    def residuals(xf, _):
        res = with_film(xf).simulate(Hold(jnp.asarray(1.20)), t12_end, t12, rtol=1e-5,
                                     atol=1e-8, throw=False, adjoint=diffrax.ForwardMode())
        r = jnp.log10(jnp.maximum(jnp.abs(res.i), 1e-12)) - jnp.log10(np.maximum(np.abs(i12), 1e-12))
        return jnp.where(sel, r, 0.0)

    t0 = time.time()
    xf0 = jnp.array([-1.0, -5.5])
    sol = optx.least_squares(residuals, optx.LevenbergMarquardt(rtol=1e-6, atol=1e-6), xf0,
                             max_steps=a.maxiter, throw=False)
    xf = sol.value
    rms12 = float(jnp.sqrt(jnp.sum(residuals(xf, None) ** 2) / sel.sum()))
    cell = with_film(xf)
    print(f"[{a.tag}] film fit on +1.20 V: RMS {rms12:.3f} dec; log10 kp={float(xf[0]):.3f}, "
          f"log10 Df={float(xf[1]):.3f} ({time.time() - t0:.0f} s)", flush=True)

    # blind predictions
    preds = {}
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))
    for ax, (name, E, fname) in zip(axes[:3], (("+1.20 V (fit)", 1.20, "fig4c_hold_1.20V.csv"),
                                               ("+0.95 V (predict)", 0.95, "fig4b_hold_0.95V.csv"),
                                               ("+1.80 V (predict)", 1.80, "si_figS5_1ks_hold_1.80V.csv"))):
        d = read_csv(fname)
        td = jnp.asarray(d["t_s"])
        res = cell.simulate(Hold(jnp.asarray(E)), float(d["t_s"][-1]), td, rtol=1e-5, atol=1e-8, throw=False)
        ok = np.abs(d["i_A_cm2"]) > 1e-4
        rms = float(np.sqrt(np.mean((np.log10(np.abs(np.asarray(res.i))[ok])
                                     - np.log10(np.abs(d["i_A_cm2"])[ok])) ** 2)))
        G = np.asarray(res.Gamma)
        onset = float(np.asarray(res.t)[np.argmax(G > 1e-8)]) if (G > 1e-8).any() else None
        preds[name] = {"rms_decades": rms, "film_onset_s": onset,
                       "Q_model_C_cm2": float(np.trapezoid(np.asarray(res.i), np.asarray(res.t))),
                       "Q_data_C_cm2": float(np.trapezoid(d["i_A_cm2"], d["t_s"]))}
        ax.plot(d["t_s"], d["i_A_cm2"], "k.", ms=2, label="Chan 2023")
        ax.plot(np.asarray(res.t), np.asarray(res.i), "r-", label="model")
        ax.set_title(f"{name}: RMS {rms:.2f} dec, film onset {onset if onset is None else round(onset)} s")
        ax.set_xlabel("t (s)"); ax.set_ylabel("i (A/cm²)"); ax.legend(fontsize=7)
        if E == 1.80:
            ax.set_xscale("log"); ax.set_yscale("log")
    E_d, i_d, _ = L.load_data()
    lsv = read_csv("fig4a_lsv_1mVs.csv")
    an = lsv["branch"] >= 1
    t_end = float((lsv["E_V_K"][an].max() - L.E_START) / L.RATE)
    ts = jnp.linspace(0.0, t_end, 600)
    res = cell.simulate(Sweep(jnp.asarray(L.E_START), jnp.asarray(L.RATE)), t_end, ts, rtol=1e-5,
                        atol=1e-8, throw=False)
    Em, im = np.asarray(res.E_app), np.abs(np.asarray(res.i))
    k = np.argmax(np.where((Em > 0.95) & (Em < 1.2), im, 0))   # anodic saturation peak only
    preds["LSV"] = {"peak_E_V": float(Em[k]), "peak_i": float(im[k]),
                    "i_at_1.4V": float(np.interp(1.4, Em, im)), "data_peak_E_V": 1.004,
                    "data_peak_i": 0.0789, "data_i_at_1.4V": 0.158}
    axes[3].semilogx(lsv["i_abs_A_cm2"], lsv["E_V_K"], "k.", ms=2, label="Chan 2023 Fig 4a")
    axes[3].semilogx(im, Em, "r-", label="model (film predicted)")
    axes[3].set_xlabel("|i| (A/cm²)"); axes[3].set_ylabel("E (V vs K⁺/K)"); axes[3].legend(fontsize=7)
    axes[3].set_title(f"LSV: peak {Em[k]:.3f} V / {im[k]:.3f} A/cm² (data 1.004 V / 0.079)")
    fig.suptitle(f"pure Cr salt film, closure {a.tag}")
    fig.tight_layout(); fig.savefig(out / f"film_{a.tag}.png", dpi=130)
    with open(out / f"film_{a.tag}.json", "w") as f:
        json.dump({"tag": a.tag, "film": {"log10_kp": float(xf[0]), "log10_Df": float(xf[1]),
                                          "porosity": 0.5}, "rms_fit_1.20V": rms12,
                   "predictions": preds}, f, indent=2)
    for k_, v in preds.items():
        print(f"   {k_}: " + ", ".join(f"{kk}={vv:.4g}" if isinstance(vv, float) else f"{kk}={vv}"
                                       for kk, vv in v.items()), flush=True)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
