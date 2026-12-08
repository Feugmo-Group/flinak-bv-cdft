"""LAMMPS data file: eutectic FLiNaK (LiF 46.5, NaF 11.5, KF 42.0 mol %) with n MF_x units (NiF2, CrF2 or CrF3) at 873 K.

Revision (JES referees): generalises make_flinak_cr.py to Ni(II) and Cr(II) solutes. The oxidation state enters
only through the stoichiometry (x F per metal, so the cell is neutral for M^x+); ReaxFF/QEq assigns the charges.
Atom types follow the pair_coeff order of the ReaxFF file: 1 Cr, 2 Ni, 3 F, 4 Li, 5 Na, 6 K. The box is sized to
the experimental FLiNaK density at 873 K (2.034 g/cm3, Williams et al. 2006) and atoms are placed at random with a
minimum separation (random start, no pre-built complex), so the structure must be minimised and equilibrated.

  python make_flinak_mfx.py --metal Ni --x 2 --pairs 1200 --nm 3 --seed 31 --out flinak_nif2_s1.data
  python make_flinak_mfx.py --metal Cr --x 2 --pairs 1200 --nm 3 --seed 41 --out flinak_crf2_s1.data
  python make_flinak_mfx.py --metal Cr --x 3 --pairs 1200 --nm 3 --seed 51 --out flinak_crf3_s1.data
"""

import argparse

import numpy as np

MASS = {1: 51.9962, 2: 58.6934, 3: 18.9984, 4: 6.941, 5: 22.9898, 6: 39.0983}
FRAC = {"Li": 0.465, "Na": 0.115, "K": 0.420}
TYPE = {"Cr": 1, "Ni": 2, "F": 3, "Li": 4, "Na": 5, "K": 6}
DENSITY = 2.0342  # g/cm3, 873 K


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--metal", choices=["Cr", "Ni"], default="Cr")
    ap.add_argument("--x", type=int, default=3, help="F per metal (oxidation state)")
    ap.add_argument("--pairs", type=int, default=1200, help="MF formula units of the solvent")
    ap.add_argument("--nm", type=int, default=3, help="MF_x units")
    ap.add_argument("--dmin", type=float, default=1.7, help="minimum initial separation (Angstrom)")
    ap.add_argument("--mmin", type=float, default=8.0, help="minimum initial metal-metal separation (Angstrom)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="flinak_mfx.data")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    n = {m: int(round(f * a.pairs)) for m, f in FRAC.items()}
    n["Li"] += a.pairs - sum(n.values())
    species = [a.metal] * a.nm + ["F"] * (a.pairs + a.x * a.nm)
    for m in ("Li", "Na", "K"):
        species += [m] * n[m]
    mass = sum(MASS[TYPE[s]] for s in species)
    L = (mass * 1.66054 / DENSITY) ** (1 / 3)
    pos, spec = [], []

    def ok(r, dmin, among=None):
        P = np.array(pos if among is None else [p for p, s in zip(pos, spec) if s == among])
        return len(P) == 0 or np.min(np.linalg.norm((P - r + L / 2) % L - L / 2, axis=1)) > dmin

    # metals first, kept apart so the solutes start as isolated ions
    for _ in range(a.nm):
        for _ in range(20000):
            r = rng.uniform(0, L, 3)
            if ok(r, a.mmin, a.metal):
                pos.append(r); spec.append(a.metal); break
        else:
            raise SystemExit("could not place the metals; lower --mmin")
    rest = species[a.nm:]
    for k in rng.permutation(len(rest)):
        for _ in range(20000):
            r = rng.uniform(0, L, 3)
            if ok(r, a.dmin):
                pos.append(r); spec.append(rest[k]); break
        else:
            raise SystemExit("could not place all atoms; lower --dmin")
    order = rng.permutation(len(spec))
    conc = a.nm / (L ** 3 * 1e-27) / 6.02214e23   # mol/L
    with open(a.out, "w") as f:
        f.write(f"FLiNaK + {a.nm} {a.metal}F{a.x}, {len(spec)} atoms, L = {L:.3f} A, {conc:.3f} mol/L\n\n")
        f.write(f"{len(spec)} atoms\n6 atom types\n\n")
        f.write(f"0 {L:.4f} xlo xhi\n0 {L:.4f} ylo yhi\n0 {L:.4f} zlo zhi\n\nMasses\n\n")
        f.writelines(f"{t} {m}\n" for t, m in MASS.items())
        f.write("\nAtoms # charge\n\n")
        for k, i in enumerate(order, 1):
            r = pos[i]
            f.write(f"{k} {TYPE[spec[i]]} 0.0 {r[0]:.4f} {r[1]:.4f} {r[2]:.4f}\n")
    print(f"{len(spec)} atoms in a {L:.2f} A box; {dict(n)}, {a.nm} {a.metal}F{a.x}, {conc:.3f} mol/L")


if __name__ == "__main__":
    main()
