"""Double-layer effect at fixed parameters under the consistent rate law (three-referee revision): the factor D(U)
on the Ni (and Cr) rate at the hold potentials, and the reduced-model charge after 10 ks with the parameters of the
no-double-layer fit, per closure and E_pzc.  python examples/chan2024_ni20cr_flinak/fixed_param_effect.py"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(HERE))
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

import fit_ni20cr as M  # noqa: E402
from ionax.bvddft.electrode import InnerEDL, frumkin_factor  # noqa: E402

R = ROOT / "results/bvddft/chan2024/revision3"
base = json.load(open(R / "ni20cr/ni20cr_none.json"))["params"]
x = jnp.asarray([base[n] for n in M.NAMES])
aNi = base["alphaNi_physical"]
out = {}
for clo, eps, cplx in [("pb", 2, False), ("fmt", 2, False), ("ddft", 2, False), ("ddft", 5, False),
                       ("ddft", 2, True), ("ddft", 5, True)]:
    M.TRACE_NAMES, M.TABLE_TAG = (("CrF4(2-)", "CrF6(3-)", "NiF4(2-)"), "_complex") if cplx else (("Cr2+", "Cr3+", "Ni2+"), "")
    M.Z_TRACE = (-2.0, -3.0, -2.0) if cplx else (2.0, 3.0, 2.0)
    M.FORM = "frumkin"
    tab = M.load_table(clo, eps)
    for epzc in (0.85, 1.1):
        M.NI_EDL = InnerEDL.from_table(tab, M.TRACE_NAMES, E_pzc=epzc)
        row = {}
        for E in (1.75, 1.90, 2.10):
            DNi = float(frumkin_factor(M.NI_EDL, jnp.asarray(E), 2, M.Z_TRACE[2], 2.0, aNi, M.L.VT))
            DCr = float(frumkin_factor(M.NI_EDL, jnp.asarray(E), 1, M.Z_TRACE[1], 3.0, 0.54, M.L.VT))
            Q, parts = M.reduced_Q(x, E, jnp.asarray([1e4]))
            row[f"{E:.2f}"] = dict(D_Ni=DNi, D_Cr=DCr, Q=float(Q[0]), Q_Ni=float(parts["Q_Ni"][0]))
        key = f"{clo}_eps{eps}{'_complex_ligand' if cplx else ''}_epzc{epzc}"
        out[key] = row
        print(key, " ".join(f"{E}: D_Ni {v['D_Ni']:.3g} D_Cr {v['D_Cr']:.3g} Q {v['Q']:.3g}" for E, v in row.items()), flush=True)
M.NI_EDL = None
Q0 = {f"{E:.2f}": float(M.reduced_Q(x, E, jnp.asarray([1e4]))[0][0]) for E in (1.75, 1.90, 2.10)}
print("none", Q0)
out["none"] = Q0
json.dump(out, open(R / "fixed_param_effect.json", "w"), indent=1)
