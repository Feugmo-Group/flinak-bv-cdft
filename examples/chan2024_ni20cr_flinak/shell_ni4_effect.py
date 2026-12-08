"""Shell-charge complexes and [NiF6]4- (charge -4) at eps = 5 (three-referee revision): the factor D(U) on the
Ni and Cr rates at the hold potentials and the reduced-model charge after 10 ks at the no-double-layer parameters,
against the point-charge complex table.  python examples/chan2024_ni20cr_flinak/shell_ni4_effect.py"""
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
M.TRACE_NAMES = ("CrF4(2-)", "CrF6(3-)", "NiF4(2-)")
M.FORM = "frumkin"
out = {}
for key, f, zni in [("point", ROOT / "results/bvddft/chan2024/inner/frumkin_ddft_eps5_complex.npz", -2.0),
                    ("shell", R / "inner/frumkin_ddft_eps5_complex_shell.npz", -2.0),
                    ("ni4", R / "inner/frumkin_ddft_eps5_complex_ni4.npz", -4.0)]:
    z = np.load(f)
    tab = M.L.FrumkinTable(U=z["U"], F=z["F"], ln_F=np.log(z["F"]), phi_rp=z["phi_rp"], dmu_rp=z["dmu_rp"],
                           sigma=z["sigma"], converged=z["converged"], names=tuple(str(n) for n in z["names"]))
    M.Z_TRACE = (-2.0, -3.0, zni)
    for epzc in (0.85, 1.1):
        M.NI_EDL = InnerEDL.from_table(tab, M.TRACE_NAMES, E_pzc=epzc)
        row = {}
        for E in (1.75, 1.90, 2.10):
            DNi = float(frumkin_factor(M.NI_EDL, jnp.asarray(E), 2, zni, 2.0, aNi, M.L.VT))
            DCr = float(frumkin_factor(M.NI_EDL, jnp.asarray(E), 1, -3.0, 3.0, 0.54, M.L.VT))
            Q, parts = M.reduced_Q(x, E, jnp.asarray([1e4]))
            row[f"{E:.2f}"] = dict(D_Ni=DNi, D_Cr=DCr, Q=float(Q[0]))
        out[f"{key}_epzc{epzc}"] = row
        print(f"{key}_epzc{epzc}", " ".join(f"{E}: D_Ni {v['D_Ni']:.3g} D_Cr {v['D_Cr']:.3g} Q {v['Q']:.3g}"
                                            for E, v in row.items()), flush=True)
json.dump(out, open(R / "shell_ni4_effect.json", "w"), indent=1)
