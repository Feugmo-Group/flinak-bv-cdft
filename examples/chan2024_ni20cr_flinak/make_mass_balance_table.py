"""Charge balance of the Ni20Cr holds (three-referee revision, referee 1 major 2): measured charge, the charge to
remove all Cr from the measured dealloyed layer, the metal found in the frozen salt by ICP-MS (Chan 2024 Table S1,
increment over the as-prepared salt, 30 g of salt, exposed area 1.25 cm2), and the split of the no-double-layer fit.
Writes manuscript/jes_flinak/si_massbalance_table.tex.   python examples/chan2024_ni20cr_flinak/make_mass_balance_table.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
F, C_CR, AREA, M_SALT = 96485.33212, 0.034, 1.25, 30.0          # C/mol, mol/cm3, cm2, g
ICP = {"0": (0.67, 2.42), 1.75: (1.36, 2.59), 1.90: (2.06, 40.8), 2.10: (21.1, 104.0)}   # ppm Cr, Ni
LAYER = {1.75: 0.81, 1.90: 10.9, 2.10: 12.0}                      # um, Chan 2024 Table II
fit = json.load(open(ROOT / "results/bvddft/chan2024/revision3/ni20cr/ni20cr_none.json"))["potentials"]
rows = []
for E in (1.75, 1.90, 2.10):
    P = fit[str(E) if str(E) in fit else f"{E:.1f}"] if False else fit[{1.75: "1.75", 1.90: "1.9", 2.10: "2.1"}[E]]
    q_meas = P["Q10ks_data"]
    q_layer = 3 * F * C_CR * LAYER[E] * 1e-4
    dcr, dni = (ICP[E][0] - ICP["0"][0]), (ICP[E][1] - ICP["0"][1])
    q_cr_salt = 3 * F * dcr * 1e-6 * M_SALT / 52.00 / AREA
    q_ni_salt = 2 * F * dni * 1e-6 * M_SALT / 58.69 / AREA
    rows.append((E, q_meas, q_layer, q_cr_salt, q_ni_salt, P["Q_I"] + P["Q_front"], P["Q_Ni"]))
    print(f"{E:+.2f} V: Q {q_meas:.3g}; full Cr removal from layer {q_layer:.3g}; salt Cr {q_cr_salt:.3g}, Ni {q_ni_salt:.3g}; "
          f"model Cr {rows[-1][5]:.3g}, Ni {rows[-1][6]:.3g} C/cm2")
lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
         r" & measured & Cr in layer & Cr in salt & Ni in salt & model, Cr & model, Ni \\",
         r"hold & $Q$ & $3\mathcal{F}c_\mathrm{Cr}w$ & ICP-MS & ICP-MS & & \\", r"\midrule"]
for E, *v in rows:
    lines.append(f"+{E:.2f}~V & " + " & ".join(f"{x:.3g}" for x in v) + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(ROOT / "manuscript/jes_flinak").mkdir(parents=True, exist_ok=True)
(ROOT / "manuscript/jes_flinak/si_massbalance_table.tex").write_text("\n".join(lines) + "\n")
