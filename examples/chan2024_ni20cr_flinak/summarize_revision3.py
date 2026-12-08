"""Summaries of the three-referee revision runs (results/bvddft/chan2024/revision3): best of the k_Ni starts per
configuration for Ni20Cr, and the pure-Cr fits.  python examples/chan2024_ni20cr_flinak/summarize_revision3.py"""
import collections
import glob
import json
import re
from pathlib import Path

R = Path(__file__).resolve().parents[2] / "results/bvddft/chan2024/revision3"
best = collections.OrderedDict()
for f in sorted(glob.glob(str(R / "ni20cr/ni20cr_*.json"))):
    d = json.load(open(f))
    key = re.sub(r"_k-\d+$", "", Path(f).stem[7:])
    P = d["potentials"]
    row = dict(rms=d["rms_fit_logQ_reduced"], Q=[P[e]["Q10ks_reduced"] for e in ("1.75", "1.9", "2.1")],
               dep=[P[e]["Cr_depth_um"] for e in ("1.75", "1.9")], Ecrit=d["params"]["E_crit"],
               lcsat=d["params"]["log10_csatNi"], aNi=d["params"]["alphaNi_physical"], QNi=P["2.1"]["Q_Ni"],
               E0Ni=d["params"]["E0_Ni"], kNi=d["params"]["log10_kNi"], Qc=P["1.75"].get("Q_cath", 0.0))
    if key not in best or row["rms"] < best[key]["rms"]:
        best[key] = row
json.dump(best, open(R / "ni20cr_best.json", "w"), indent=1)
for k, v in best.items():
    print(f"{k:58s} rms {v['rms']:.3f} Q {v['Q'][0]:.2f}/{v['Q'][1]:.1f}/{v['Q'][2]:.0f} dep {v['dep'][0]:.2f}/{v['dep'][1]:.1f} "
          f"Ecrit {v['Ecrit']:.3f} csat {10**v['lcsat']*1e3:.3g}M aNi {v['aNi']:.2f} E0Ni {v['E0Ni']:.3f} QNi {v['QNi']:.0f} Qc {v['Qc']:.2f}")
print()
for f in sorted(glob.glob(str(R / "pure_cr/fit_*.json"))):
    d = json.load(open(f)); p = d["params"]; b = d["branchwise"]; u = d.get("uncertainty", {})
    print(f"{Path(f).stem[4:]:58s} rms {d['rms_decades']:.3f} (ca {b['rms_cathodic']:.3f} an {b['rms_anodic']:.3f}) "
          f"x{b['zero_crossings']} a1 {p['alpha1']:.3f} {p['tafel_mV_dec_Cr']:.0f} mV/dec E0 {p['E0_1']:.3f} "
          f"Epzc {p.get('E_pzc', float('nan')):.3f} ilim {10**p.get('log10_ilim', float('nan')):.3g} rho1 {u.get('rho1', float('nan')):.2f}")
