"""Blind validation of the Ni20Cr polarization curve (plan P2.8b).

The Ni20Cr model fitted on the potentiostatic holds (fit_ni20cr.py, P2.6) is
used without refitting to simulate the 1 mV/s LSV of Chan et al. 2024 Fig 1b/c.
Compared, per double-layer closure:
  * |i| at 1.80, 1.95, 2.10, 2.30 V (Fig 1b anodic, as measured),
  * RMS in log10 |i| over 1.75-2.40 V against Fig 1b,
  * the plateau / limiting current (~0.09-0.1 A/cm2) against the iR- and
    cathodic-corrected Fig 1c curve.

  python examples/chan2024_ni20cr_flinak/validate_polarization.py --closures none pb ddft
"""

import argparse
import json
import os
import sys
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
import fit_pure_cr_lsv as L  # noqa: E402
from ionax.bvddft.cell1d import Sweep  # noqa: E402
from ionax.bvddft.electrode import InnerEDL  # noqa: E402

E_START, E_END, RATE = 1.60, 2.60, 1e-3
PROBES = (1.80, 1.95, 2.10, 2.30)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--closures", nargs="+", default=["none", "pb", "ddft"])
    ap.add_argument("--eps", type=float, default=2.0)
    ap.add_argument("--film-limits-ni", action="store_true",
                    help="sensitivity variant: the salt film also limits Ni dissolution")
    a = ap.parse_args()
    out = ROOT / "results/bvddft/chan2024/polarization"
    out.mkdir(parents=True, exist_ok=True)

    b = N.read_csv("fig1b_lsv_Ni20Cr_anodic.csv")
    Eb, ib = b["E_V_vs_KK"], b["abs_i_A_cm2"]
    order = np.argsort(Eb)
    Eb, ib = Eb[order], ib[order]
    c = N.read_csv("fig1c_lsv_Ni20Cr_corrected.csv")
    data_probe = {E: float(np.interp(E, Eb, ib)) for E in PROBES}
    plateau_data = float(np.max(c["i_A_cm2"][(c["E_V_vs_KK"] > 2.1) & (c["E_V_vs_KK"] < 2.5)]))

    summary = {"data": {"probes_A_cm2": data_probe, "plateau_corrected_A_cm2": plateau_data}}
    curves = {"E_data": Eb, "i_data": ib}   # for the publication figure (make_figures.py, Fig 6)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.semilogx(ib, Eb, "k.", ms=2, label="Chan 2024 Fig 1b (Ni20Cr)")
    for closure in a.closures:
        tag = closure if closure == "none" else f"{closure}_eps{a.eps:g}_contact"
        fitf = ROOT / f"results/bvddft/chan2024/ni20cr/ni20cr_{tag}.json"
        if not fitf.exists():
            print(f"[{tag}] no Ni20Cr fit yet ({fitf.name}); skipped", flush=True)
            continue
        fit = json.load(open(fitf))
        lsv = json.load(open(ROOT / f"results/bvddft/chan2024/pure_cr_lsv/fit_{tag}_lumped3_concentration.json"))
        fp = ROOT / f"results/bvddft/chan2024/pure_cr_film/film_{tag}_lumped3_concentration.json"
        film_p = json.load(open(fp))["film"] if fp.exists() else {"log10_kp": -0.81, "log10_Df": -4.04}
        edl = None if closure == "none" else InnerEDL.from_table(
            L.load_table(closure, a.eps), ("Cr2+", "Cr3+", "Ni2+"), E_pzc=1.8)
        x = jnp.asarray([fit["params"][n] for n in N.NAMES])
        cell = N.build(x, lsv["params"], film_p, edl, closure, film_limits_ni=a.film_limits_ni)
        t_end = (E_END - E_START) / RATE
        res = cell.simulate(Sweep(jnp.asarray(E_START), jnp.asarray(RATE)), t_end,
                            jnp.linspace(0.0, t_end, 500), rtol=1e-5, atol=1e-8, throw=False,
                            solver="kvaerno3")
        Em, im = np.asarray(res.E_app), np.abs(np.asarray(res.i))
        probes = {E: float(np.interp(E, Em, im)) for E in PROBES}
        win = (Eb > 1.75) & (Eb < 2.40)
        rms = float(np.sqrt(np.mean((np.log10(np.maximum(np.interp(Eb[win], Em, im), 1e-12))
                                     - np.log10(ib[win])) ** 2)))
        plateau = float(np.max(im[(Em > 2.1) & (Em < 2.5)]))
        summary[tag] = {"probes_A_cm2": probes, "rms_log_1p75_2p40": rms, "plateau_A_cm2": plateau}
        curves[f"E_{tag}"], curves[f"i_{tag}"] = Em, im
        ax.semilogx(im, Em, "-", label=f"{tag}: RMS {rms:.2f} dec")
        print(f"[{tag}] RMS {rms:.3f} dec over 1.75-2.40 V; plateau {plateau:.3g} vs {plateau_data:.3g} A/cm2; "
              + ", ".join(f"i({E})={probes[E]:.2e} (data {data_probe[E]:.2e})" for E in PROBES), flush=True)
    ax.set_xlabel("|i| (A/cm²)"); ax.set_ylabel("E (V vs K⁺/K)"); ax.set_ylim(1.6, 2.6)
    ax.set_title("Ni20Cr 1 mV/s LSV: blind prediction"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / f"ni20cr_lsv_eps{a.eps:g}{'_filmNi' if a.film_limits_ni else ''}.png", dpi=140)
    sfx = "_filmNi" if a.film_limits_ni else ""
    np.savez(out / f"ni20cr_lsv_eps{a.eps:g}{sfx}_curves.npz", **curves)
    with open(out / f"ni20cr_lsv_eps{a.eps:g}{sfx}.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
