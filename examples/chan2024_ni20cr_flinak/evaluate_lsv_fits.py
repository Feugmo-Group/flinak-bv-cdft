"""Branch-wise evaluation of the pure-Cr LSV fits per closure (plan P2.7/P2.8a).

A single log-space RMS rewards sign changes near the OCP (plan P4.2
correction), so every saved fit is re-simulated and scored on:
  * RMS in log10|i| on the cathodic branch (E < OCP_data - 15 mV) and the anodic
    branch (E > OCP_data + 15 mV) separately,
  * the model OCP (first zero crossing) vs the data OCP (0.918 V),
  * the number of zero crossings of the model current (> 1 is unphysical here),
  * the anodic current at 0.95 and 1.0 V vs the data.

  python examples/chan2024_ni20cr_flinak/evaluate_lsv_fits.py
"""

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
import numpy as np  # noqa: E402

jax.config.update("jax_enable_x64", True)

import fit_pure_cr_lsv as L  # noqa: E402
from ionax.bvddft.cell1d import Sweep  # noqa: E402
from ionax.bvddft.electrode import InnerEDL  # noqa: E402

RES = ROOT / "results/bvddft/chan2024/pure_cr_lsv"
TAGS = [("none", None, "contact"), ("pb", 2, "contact"), ("pb", 5, "contact"), ("fmt", 2, "contact"),
        ("ddft", 2, "contact"), ("ddft", 5, "contact"), ("pb", 2, "outer"), ("ddft", 2, "outer"),
        ("ddft", 5, "outer")]


def rebuild(p, clo, eps, plane="contact"):
    x = np.array(L.X0, float)
    inv = lambda al: (np.log((al - 0.05) / 0.9 / (1 - (al - 0.05) / 0.9)) + 2) / 4
    for k in ("log10_k1", "E0_1", "log10_ic0", "E_c", "log10_ilim"):
        x[L.NAMES.index(k)] = p[k]
    x[L.NAMES.index("alpha1")] = inv(p["alpha1"])
    x[L.NAMES.index("b_c")] = np.log(np.expm1(p["b_c"] - 0.01))
    if "E_pzc" in p:
        x[L.NAMES.index("E_pzc")] = p["E_pzc"]
    edl = None if clo == "none" else InnerEDL.from_table(L.load_table(clo, eps, plane), ("Cr2+", "Cr3+"), 0.9)
    return L.build(jnp.asarray(x), edl, clo, "lumped3", "concentration")


def main():
    E_d, i_d, ocp = L.load_data()
    t_end = (L.E_PEAK - L.E_START) / L.RATE
    out = {}
    for clo, eps, plane in TAGS:
        tag = "none" if clo == "none" else f"{clo}_eps{eps}_{plane}"
        f = RES / f"fit_{tag}_lumped3_concentration.json"
        if not f.exists():
            print(f"{tag:22s} (no fit yet)")
            continue
        fit = json.load(open(f))
        cell = rebuild(fit["params"], clo, eps, plane)
        res = cell.simulate(Sweep(jnp.asarray(L.E_START), jnp.asarray(L.RATE)), t_end,
                            jnp.linspace(0.0, t_end, 1200), rtol=1e-5, atol=1e-8)
        Em, im = np.asarray(res.E_app), np.asarray(res.i)
        crossings = np.where(np.diff(np.sign(im)) != 0)[0]
        ocp_m = float(Em[crossings[0]]) if len(crossings) else None
        cath, anod = E_d < ocp - 0.015, E_d > ocp + 0.015
        lm = np.log10(np.maximum(np.abs(np.interp(E_d, Em, im)), 1e-12))
        r = lm - np.log10(np.abs(i_d))
        row = {"rms_all": float(np.sqrt(np.mean(r**2))),
               "rms_cathodic": float(np.sqrt(np.mean(r[cath] ** 2))),
               "rms_anodic": float(np.sqrt(np.mean(r[anod] ** 2))),
               "ocp_model_V": ocp_m, "ocp_data_V": ocp, "zero_crossings": int(len(crossings)),
               "i_0.95V_model": float(np.interp(0.95, Em, im)), "i_1.00V_model": float(np.interp(0.999, Em, im)),
               "i_0.95V_data": float(np.interp(0.95, E_d, i_d)), "i_1.00V_data": float(np.interp(0.999, E_d, i_d))}
        out[tag] = row
        print(f"{tag:22s} RMS all {row['rms_all']:.3f} | cath {row['rms_cathodic']:.3f} | anod {row['rms_anodic']:.3f} dec; "
              f"OCP {ocp_m} vs {ocp:.3f} V; crossings {row['zero_crossings']}; "
              f"i(1.0 V) {row['i_1.00V_model']:.3g} vs {row['i_1.00V_data']:.3g}", flush=True)
    with open(RES / "branchwise_evaluation.json", "w") as fh:
        json.dump(out, fh, indent=2)


if __name__ == "__main__":
    main()
