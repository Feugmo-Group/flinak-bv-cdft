"""LaTeX table of the Ni20Cr sensitivity runs for the Supplementary Information.

Reads results/bvddft/chan2024/ni20cr/ni20cr_sensitivity.json (written by ni20cr_sensitivity.py collect) and writes
manuscript/jes_flinak/si_sensitivity_table.tex. Run from the repository root.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
d = json.load(open(ROOT / "results/bvddft/chan2024/ni20cr/ni20cr_sensitivity.json"))

rows = [
    ("Ohmic resistance (constant)", [("Rs0", "$R_s = 0$"), ("Rs1", "$R_s = 1$~\\si{\\ohm.cm^2} (baseline)"), ("Rs3", "$R_s = 3$~\\si{\\ohm.cm^2}")]),
    ("Ohmic resistance (time-dependent)", [("Rst0.5", "$R_s(t)$ of H.~L. Chan et al.~\\cite{Chan2024}, $\\times 0.5$"), ("Rst1", "$R_s(t)$, $\\times 1$"), ("Rst2", "$R_s(t)$, $\\times 2$")]),
    ("\\ce{NiF2} solubility", [("csat0.005", "5~mol\\,L$^{-1}$"), ("csat0.002", "2~mol\\,L$^{-1}$"), ("csat0.00055", "0.55~mol\\,L$^{-1}$ (pure Ni)"), ("baseline", "free (24~mol\\,L$^{-1}$)")]),
    ("Width of the step at $E_\\mathrm{crit}$", [("step5mV", "5~mV"), ("step20mV", "20~mV")]),
]
lines = []
for grp, cases in rows:
    lines.append("\\multicolumn{7}{l}{\\emph{%s}} \\\\" % grp)
    for key, label in cases:
        c = d[key]; p = c["potentials"]
        q = [p[v]["Q10ks_reduced"] for v in ("1.75", "1.9", "2.1")]
        h = p["1.9"]["front_depth_um"]
        fmt = lambda x: ("%.2f" % x if x < 10 else "%.1f" % x if x < 100 else "%.0f" % x)
        lines.append("\\quad %s & %.3f & %.3f & %s & %s & %s & %.1f \\\\" % (label, c["rms_fit_logQ"], c["E_crit"], fmt(q[0]), fmt(q[1]), fmt(q[2]), h))
tex = ("\\begin{tabular}{lcccccc}\n\\toprule\n"
       " & RMS & $E_\\mathrm{crit}$ & \\multicolumn{3}{c}{$Q$ at 10 ks (\\si{C.cm^{-2}})} & depth \\\\\n"
       "\\cmidrule(lr){4-6}\n"
       "Case & (decade) & (V) & +1.75~V & +1.90~V & +2.10~V & +1.90~V (\\si{\\micro m}) \\\\\n\\midrule\n"
       + "\n".join(lines) + "\n\\midrule\nMeasured & & & 2.15 & 41.4 & 151 & $10.9 \\pm 3.45$ \\\\\n\\bottomrule\n\\end{tabular}\n")
out = ROOT / "manuscript/jes_flinak/si_sensitivity_table.tex"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(tex)
print(tex)
