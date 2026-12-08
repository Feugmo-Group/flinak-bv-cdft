"""Sensitivity of the fluoro-complex Frumkin tables to charge and size (review point 2).

Writes variant system YAMLs with scaled charge or diameter of the three complexes, runs inner_tables.py (ddft,
size continuation) for each at eps = 2 and 5, and collects ln F and the reaction-plane potential in one JSON.

  python scan_complex.py run        # launches the table runs in parallel (about an hour on CPU)
  python scan_complex.py collect    # writes results/bvddft/chan2024/inner/complex_scan_summary.json
"""

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT / "configs/system/flinak_ni20cr_complex.yaml"
OUT = ROOT / "results/bvddft/chan2024/inner"
VARDIR = OUT / "variants"
PY = sys.executable
# name: (Z of CrF4, CrF6, NiF4; diameter shift in nm)
VARIANTS = {
    "z1": ((-1, -1, -1), 0.0),
    "z2": ((-1, -2, -1), 0.0),
    "sp": ((-2, -3, -2), +0.1),
    "sm": ((-2, -3, -2), -0.1),
}
TRACES = ["CrF4(2-)", "CrF6(3-)", "NiF4(2-)"]


def write_variant(name):
    zs, ds = VARIANTS[name]
    text = BASE.read_text()
    for sp, z in zip(TRACES, zs):
        text = re.sub(rf"({re.escape(sp)}:\s*\{{Z: )-?\d+(,\s*sigma_nm: )([0-9.]+)",
                      lambda m: f"{m.group(1)}{z}{m.group(2)}{float(m.group(3)) + ds:.3f}", text)
    VARDIR.mkdir(parents=True, exist_ok=True)
    f = VARDIR / f"flinak_complex_{name}.yaml"
    f.write_text(text)
    return f


def run():
    procs = []
    for name in VARIANTS:
        cfg = write_variant(name)
        for eps, dU in ((2, 0.1), (5, 0.02)):
            cmd = [PY, str(HERE / "inner_tables.py"), "--eps", str(eps), "--Umax", "1.0", "--dU", str(dU),
                   "--closures", "ddft", "--config", str(cfg), "--traces", *TRACES, "--reacting", "CrF6(3-)",
                   "--tag", f"_complex_{name}", "--ramp", "12", "--out", str(OUT)]
            log = open(OUT / f"scan_{name}_eps{eps}.log", "w")
            procs.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT))
    # base tables with a thin reaction zone (value at contact) for the contact-versus-zone comparison
    for eps, dU in ((2, 0.1), (5, 0.02)):
        cmd = [PY, str(HERE / "inner_tables.py"), "--eps", str(eps), "--Umax", "1.0", "--dU", str(dU),
               "--closures", "ddft", "--config", str(BASE), "--traces", *TRACES, "--reacting", "CrF6(3-)",
               "--tag", "_complex_thin", "--ramp", "12", "--Delta", "0.05", "--out", str(OUT)]
        log = open(OUT / f"scan_thin_eps{eps}.log", "w")
        procs.append(subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT))
    for p in procs:
        p.wait()


def collect():
    rows = {}
    for eps in (2, 5):
        for name in ["base", "thin", *VARIANTS]:
            tag = "_complex" if name == "base" else f"_complex_{name}"
            f = OUT / f"frumkin_ddft_eps{eps}{tag}.npz"
            if not f.exists():
                continue
            z = np.load(f, allow_pickle=True)
            U, F, phi, conv = z["U"], z["F"], z["phi_rp"], z["converged"].astype(bool)
            names = [str(n) for n in z["names"]]
            j = names.index("CrF6(3-)")
            sel = conv & (U >= 0.5) & (U <= 1.0)
            if not sel.any():
                continue
            rows[f"eps{eps}_{name}"] = dict(
                converged=f"{int(conv.sum())}/{len(U)}",
                lnF_hold_min=float(np.log(F[sel, j]).min()), lnF_hold_max=float(np.log(F[sel, j]).max()),
                phi_rp_hold_min=float(phi[sel, j].min()), phi_rp_hold_max=float(phi[sel, j].max()),
                lnF_U0=float(np.log(F[np.argmin(np.abs(U)), j])))
    json.dump(rows, open(OUT / "complex_scan_summary.json", "w"), indent=1)
    for k, v in rows.items():
        print(k, {a: (round(b, 2) if isinstance(b, float) else b) for a, b in v.items()})


if __name__ == "__main__":
    {"run": run, "collect": collect}[sys.argv[1]]()
