"""Ni20Cr sensitivity runs of the reduced model (review point 6): R_s, R_s(t), NiF2 solubility, front step width.

  python ni20cr_sensitivity.py run [--only rs csat rst step]   # runs fit_ni20cr.py --closure none --no-full for each case
  python ni20cr_sensitivity.py collect                          # table of the results (printed and saved as json)

Each case is one call of fit_ni20cr.py (flags --rs, --rs-table --rs-factor, --csat, --step-mV); the outputs
are results/bvddft/chan2024/ni20cr/ni20cr_none<tag>.json, where <tag> is added by fit_ni20cr.py. The curves
and parameters are read back from those files, so the table can be rebuilt without rerunning.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "results/bvddft/chan2024/ni20cr"

CASES = {
    "rs": [("Rs0", ["--rs", "0"], "_Rs0"), ("Rs1", [], ""), ("Rs3", ["--rs", "3"], "_Rs3")],
    "rst": [(f"Rst{f}", ["--rs-table", "--rs-factor", str(f)], "_Rst" if f == 1 else f"_Rst{f}") for f in (0.5, 1, 2)],
    "csat": [(f"csat{c}", ["--csat", str(c)], f"_csat{c:g}") for c in (5e-3, 2e-3, 5.5e-4)],
    "step": [(f"step{w}mV", ["--step-mV", str(w)], f"_step{w}mV") for w in (5, 20)],
}


def run(only):
    for grp in only:
        for name, flags, _ in CASES[grp]:
            if grp == "rs" and name == "Rs1":
                continue   # the baseline fit already exists
            cmd = [sys.executable, str(HERE / "fit_ni20cr.py"), "--closure", "none", "--no-full", *flags]
            print(" ".join(cmd), flush=True)
            subprocess.run(cmd, check=True)


def collect():
    rows = {}
    for grp, cases in CASES.items():
        for name, _, tag in cases:
            f = OUT / f"ni20cr_none{tag}.json"
            if not f.exists():
                continue
            d = json.load(open(f))
            p = d["params"]
            rows[name] = {"group": grp, "rms_fit_logQ": d["rms_fit_logQ_reduced"],
                          **{k: p[k] for k in ("E_crit", "E0_Ni", "log10_csatNi", "log10_Dp", "log10_hmin") if k in p},
                          "potentials": d.get("potentials")}
    base = json.load(open(OUT / "ni20cr_none.json"))
    rows["baseline"] = {"group": "rs", "rms_fit_logQ": base["rms_fit_logQ_reduced"],
                        **{k: base["params"][k] for k in ("E_crit", "E0_Ni", "log10_csatNi") if k in base["params"]},
                        "potentials": base.get("potentials")}
    json.dump(rows, open(OUT / "ni20cr_sensitivity.json", "w"), indent=1)
    print(f"{'case':14s} {'RMS(logQ)':>9s} {'E_crit':>7s} {'E0_Ni':>6s} {'log10 csat':>10s}")
    for n, r in rows.items():
        print(f"{n:14s} {r['rms_fit_logQ']:9.3f} {r.get('E_crit', float('nan')):7.3f} {r.get('E0_Ni', float('nan')):6.3f} {r.get('log10_csatNi', float('nan')):10.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["run", "collect"])
    ap.add_argument("--only", nargs="*", default=list(CASES), choices=list(CASES))
    a = ap.parse_args()
    run(a.only) if a.action == "run" else collect()
