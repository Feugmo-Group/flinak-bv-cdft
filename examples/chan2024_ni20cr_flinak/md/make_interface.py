"""LAMMPS data file: Ni20Cr (100) slab in contact with eutectic FLiNaK, periodic in all directions.

The slab (fcc Ni, 20 at.% Cr placed at random) fills the lower part of the cell; the melt (LiF 46.5, NaF 11.5,
KF 42.0 mol %) fills the rest at the density of the experimental melt, so each slab face meets the salt
(two interfaces by periodicity). Types follow the ReaxFF file: 1 Cr, 2 Ni, 3 F, 4 Li, 5 Na, 6 K. Salt atoms are
placed at random with a minimum separation, so minimise and equilibrate before use.

  python make_interface.py --nxy 6 --nz 3 --salt-nm 3.6 --seed 1 --out interface.data
"""

import argparse

import numpy as np

MASS = {1: 51.9962, 2: 58.69, 3: 18.9984, 4: 6.941, 5: 22.9898, 6: 39.0983}
FRAC = {"Li": 0.465, "Na": 0.115, "K": 0.420}
TYPE = {"Cr": 1, "Ni": 2, "F": 3, "Li": 4, "Na": 5, "K": 6}
DENSITY = 2.0342  # g/cm3, 873 K
A_LATT = 3.54  # Angstrom, fcc Ni near 873 K


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nxy", type=int, default=6, help="fcc cells along x and y")
    ap.add_argument("--nz", type=int, default=3, help="fcc cells along z in the slab")
    ap.add_argument("--xcr", type=float, default=0.20, help="Cr atom fraction in the slab")
    ap.add_argument("--salt-nm", type=float, default=3.6, help="salt thickness (nm)")
    ap.add_argument("--gap", type=float, default=2.2, help="slab-to-salt clearance (Angstrom)")
    ap.add_argument("--dmin", type=float, default=1.7, help="minimum initial separation in the salt (Angstrom)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="interface.data")
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    basis = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
    cells = np.array([[i, j, k] for i in range(a.nxy) for j in range(a.nxy) for k in range(a.nz)])
    slab = ((cells[:, None, :] + basis[None]).reshape(-1, 3)) * A_LATT
    ncr = int(round(a.xcr * len(slab)))
    is_cr = np.zeros(len(slab), bool)
    is_cr[rng.choice(len(slab), ncr, replace=False)] = True
    stype = np.where(is_cr, TYPE["Cr"], TYPE["Ni"])

    Lxy = a.nxy * A_LATT
    hs = a.nz * A_LATT
    zs0 = hs + a.gap
    Lz = zs0 + a.salt_nm * 10 + a.gap
    vol_salt = Lxy**2 * a.salt_nm * 10
    mpair = sum(f * MASS[TYPE[m]] for m, f in FRAC.items()) + MASS[3]
    pairs = int(round(DENSITY * vol_salt / 1.66054 / mpair))
    n = {m: int(round(f * pairs)) for m, f in FRAC.items()}
    n["Li"] += pairs - sum(n.values())
    species = ["F"] * pairs + [m for m in ("Li", "Na", "K") for _ in range(n[m])]

    box = np.array([Lxy, Lxy, Lz])
    pos = list(slab)
    for s in rng.permutation(len(species)):
        for _ in range(50000):
            r = np.array([rng.uniform(0, Lxy), rng.uniform(0, Lxy), rng.uniform(zs0, zs0 + a.salt_nm * 10)])
            d = np.abs(np.array(pos) - r)
            d[:, :2] = np.minimum(d[:, :2], box[:2] - d[:, :2])  # periodic in x and y; the z clearance keeps z images apart
            if np.min(np.linalg.norm(d, axis=1)) > a.dmin:
                pos.append(r)
                break
        else:
            raise SystemExit("could not place all salt atoms; lower --dmin or lengthen the salt")
    # species were drawn in permuted order: assign types to the placed salt atoms in the same order
    sp = [species[i] for i in rng.permutation(len(species))]
    types = list(stype) + [TYPE[s] for s in sp]
    with open(a.out, "w") as f:
        f.write(f"Ni{100 * (1 - a.xcr):.0f}Cr{100 * a.xcr:.0f} (100) slab + FLiNaK, {len(types)} atoms\n\n")
        f.write(f"{len(types)} atoms\n6 atom types\n\n0 {Lxy:.4f} xlo xhi\n0 {Lxy:.4f} ylo yhi\n")
        f.write(f"0 {Lz:.4f} zlo zhi\n\nMasses\n\n")
        f.writelines(f"{t} {m}\n" for t, m in MASS.items())
        f.write("\nAtoms # charge\n\n")
        for k, (t, r) in enumerate(zip(types, pos), 1):
            f.write(f"{k} {t} 0.0 {r[0]:.4f} {r[1]:.4f} {r[2]:.4f}\n")
    print(f"{len(types)} atoms: slab {len(slab)} (Cr {ncr}), salt {len(species)} ({pairs} MF pairs: {n}); "
          f"box {Lxy:.2f} x {Lxy:.2f} x {Lz:.2f} A")


if __name__ == "__main__":
    main()
