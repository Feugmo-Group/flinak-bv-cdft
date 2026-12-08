"""LAMMPS data file: eutectic FLiNaK (LiF 46.5, NaF 11.5, KF 42.0 mol %) with n_cr CrF3 units at 873 K.

Atom types follow the ReaxFF file order used in the pair_coeff line: 1 Cr, 2 Ni, 3 F, 4 Li, 5 Na, 6 K.
The box is sized to the experimental melt density (2.034 g/cm3, Williams et al. 2006) and atoms are placed
at random with a minimum separation, so the structure must be minimised and equilibrated before use.

  python make_flinak_cr.py --pairs 300 --ncr 6 --out flinak_cr.data

Second referee report (major 4). --init octahedral builds each Cr as a [CrF6] octahedron (Cr-F --bond,
random orientation) from three of its own F and three F of the solvent, so a run that stays at coordination 6 and a run that
settles at 4-5 can be told from the starting point; the default places every atom at random as before.
For a Cr content below the K3CrF6 solubility (0.05 mol/L) use one Cr in a large cell, e.g. --pairs 1650 --ncr 1
(0.03 mol/L):

  python make_flinak_cr.py --pairs 300 --ncr 6 --init octahedral --seed 11 --out flinak_cr_oct_s1.data
  python make_flinak_cr.py --pairs 1650 --ncr 1 --seed 21 --out flinak_cr_dilute_s1.data
"""

import argparse

import numpy as np

MASS = {1: 51.9962, 2: 58.69, 3: 18.9984, 4: 6.941, 5: 22.9898, 6: 39.0983}
FRAC = {"Li": 0.465, "Na": 0.115, "K": 0.420}
TYPE = {"Cr": 1, "F": 3, "Li": 4, "Na": 5, "K": 6}
DENSITY = 2.0342  # g/cm3, 873 K


def octahedral(a, rng, species, L):
    """Each Cr with six F in an octahedron (three F of its own CrF3 and three from the solvent), the rest random."""
    from collections import Counter
    left = Counter(species)
    left["F"] -= 6 * a.ncr
    left["Cr"] -= a.ncr
    if left["F"] < 0:
        raise SystemExit("not enough F for the octahedra; raise --pairs")
    axes = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
    pos, spec = [], []

    def far(trial):
        if not pos:
            return True
        P = np.array(pos)
        return all(np.min(np.linalg.norm((P - r + L / 2) % L - L / 2, axis=1)) > a.dmin for r in trial)

    for _ in range(a.ncr):
        for _ in range(20000):
            q, _r = np.linalg.qr(rng.normal(size=(3, 3)))
            c = rng.uniform(0, L, 3)
            trial = [c] + [(c + a.bond * (q @ v)) % L for v in axes]
            if far(trial):
                pos += trial
                spec += ["Cr"] + ["F"] * 6
                break
        else:
            raise SystemExit("could not place the octahedra; lower --dmin or raise the box")
    rest = [s for s, n in left.items() for _ in range(n)]
    for k in rng.permutation(len(rest)):
        for _ in range(20000):
            r = rng.uniform(0, L, 3)
            if far([r]):
                pos.append(r)
                spec.append(rest[k])
                break
        else:
            raise SystemExit("could not place all atoms; lower --dmin or raise the box")
    with open(a.out, "w") as f:
        f.write(f"FLiNaK + {a.ncr} CrF3 as [CrF6] octahedra, {len(spec)} atoms, L = {L:.3f} A\n\n{len(spec)} atoms\n6 atom types\n\n")
        f.write(f"0 {L:.4f} xlo xhi\n0 {L:.4f} ylo yhi\n0 {L:.4f} zlo zhi\n\nMasses\n\n")
        f.writelines(f"{t} {m}\n" for t, m in MASS.items())
        f.write("\nAtoms # charge\n\n")
        for k, (sp, r) in enumerate(zip(spec, pos), 1):
            f.write(f"{k} {TYPE[sp]} 0.0 {r[0]:.4f} {r[1]:.4f} {r[2]:.4f}\n")
    print(f"{len(spec)} atoms in a {L:.2f} A box; {a.ncr} octahedral [CrF6] clusters, Cr {a.ncr / (L ** 3 * 1e-3) / 0.602214:.3f} mol/L")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pairs", type=int, default=300, help="MF formula units of the solvent")
    ap.add_argument("--ncr", type=int, default=6, help="CrF3 units")
    ap.add_argument("--dmin", type=float, default=1.7, help="minimum initial separation (Angstrom)")
    ap.add_argument("--octahedral", action="store_true",
                    help="start each Cr as an octahedral [CrF6] unit (Cr-F 1.9 A) instead of random placement")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--init", choices=["random", "octahedral"], default="random")
    ap.add_argument("--bond", type=float, default=1.90, help="Cr-F distance of the octahedra (Angstrom)")
    ap.add_argument("--out", default="flinak_cr.data")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    n = {m: int(round(f * a.pairs)) for m, f in FRAC.items()}
    n["Li"] += a.pairs - sum(n.values())
    species = ["Cr"] * a.ncr + ["F"] * (a.pairs + 3 * a.ncr)
    for m in ("Li", "Na", "K"):
        species += [m] * n[m]
    mass = sum(MASS[TYPE[s]] for s in species)
    L = (mass * 1.66054 / DENSITY) ** (1 / 3)
    if a.init == "octahedral":
        return octahedral(a, rng, species, L)
    pos = []
    pre = []   # species of atoms placed before the random fill
    if a.octahedral:
        octa = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]) * 1.9
        centers = []
        while len(centers) < a.ncr:
            c = rng.uniform(0, L, 3)
            if not centers or np.min(np.linalg.norm((np.array(centers) - c + L / 2) % L - L / 2, axis=1)) > 6.0:
                centers.append(c)
        for c in centers:
            pos.append(c); pre.append("Cr")
            for o in octa:
                pos.append((c + o) % L); pre.append("F")
        for sp in pre:
            if sp == "F":
                species.remove("F")        # the Cr are already in the list
        species = [x for x in species if x != "Cr"]
    for s in rng.permutation(len(species)):
        for _ in range(20000):
            r = rng.uniform(0, L, 3)
            if not pos or np.min(np.linalg.norm((np.array(pos) - r + L / 2) % L - L / 2, axis=1)) > a.dmin:
                pos.append(r)
                break
        else:
            raise SystemExit("could not place all atoms; lower --dmin or raise the box")
    species = pre + [species[i] for i in rng.permutation(len(species))] if a.octahedral else species
    order = np.arange(len(species)) if a.octahedral else rng.permutation(len(species))
    with open(a.out, "w") as f:
        f.write(f"FLiNaK + {a.ncr} CrF3, {len(species)} atoms, L = {L:.3f} A\n\n{len(species)} atoms\n6 atom types\n\n")
        f.write(f"0 {L:.4f} xlo xhi\n0 {L:.4f} ylo yhi\n0 {L:.4f} zlo zhi\n\nMasses\n\n")
        f.writelines(f"{t} {m}\n" for t, m in MASS.items())
        f.write("\nAtoms # charge\n\n")
        for k, (s, r) in enumerate(zip([species[i] for i in order], pos), 1):
            f.write(f"{k} {TYPE[s]} 0.0 {r[0]:.4f} {r[1]:.4f} {r[2]:.4f}\n")
    print(f"{len(species)} atoms in a {L:.2f} A box; composition {dict(n)}, CrF3 {a.ncr}")


if __name__ == "__main__":
    main()
