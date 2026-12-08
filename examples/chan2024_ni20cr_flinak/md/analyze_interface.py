"""Analysis of the Ni20Cr(100) | FLiNaK ReaxFF trajectories: salt profiles, F coverage and metal dissolution.

Slab atoms are ids 1..N_SLAB (from make_interface.py); the surface plane is the outermost z of metal atoms with at
least 8 metal neighbours within 3.2 A, and d is the distance of an ion from the nearest plane (both faces are
averaged). Surface F coverage counts metal atoms with an F inside 2.776 A (Cr) or 2.48 A (Ni), the cutoffs of
Arkoub et al.; a metal atom is dissolved when it has fewer than two metal neighbours within 3.2 A.

  python analyze_interface.py T873_s1/prod.lammpstrj --skip-ps 20 --out T873_s1/interface.json
"""

import argparse
import json

import numpy as np

N_SLAB = 432
DT_PS = 0.25e-3 * 800  # dump every 800 steps of 0.25 fs
RCUT = {1: 2.776, 2: 2.48}  # Cr-F, Ni-F
EDGES = np.arange(0.0, 18.01, 0.5)  # Angstrom from the surface plane


def frames(path):
    with open(path) as f:
        while True:
            line = f.readline()
            if not line:
                return
            step = int(f.readline())
            f.readline(); n = int(f.readline())
            f.readline(); box = np.array([[float(x) for x in f.readline().split()] for _ in range(3)])
            f.readline()
            yield step, box[:, 1] - box[:, 0], np.array([f.readline().split() for _ in range(n)], float)


def mic(d, L):
    return d - L * np.round(d / L)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("traj")
    ap.add_argument("--skip-ps", type=float, default=20.0)
    ap.add_argument("--out", default="interface.json")
    a = ap.parse_args()
    prof = {t: np.zeros(len(EDGES) - 1) for t in (3, 4, 5, 6)}
    qprof = np.zeros(len(EDGES) - 1)
    nfr = 0
    cov, dis_cr, dis_ni, qcr_s, qni_s, qf_s, series = [], [], [], [], [], [], []
    for step, L, d in frames(a.traj):
        t_ps = step * 0.25e-3
        if t_ps < a.skip_ps:
            continue
        typ, q, x = d[:, 1].astype(int), d[:, 2], d[:, 3:6]
        met = d[:, 0] <= N_SLAB
        xm = x[met]
        dxy = mic(xm[:, None, :] - xm[None, :, :], L)
        r = np.linalg.norm(dxy, axis=2)
        nn = ((r < 3.2) & (r > 0)).sum(axis=1)
        zc = (np.angle(np.exp(1j * 2 * np.pi * xm[nn >= 8, 2] / L[2]).mean()) / (2 * np.pi)) * L[2]
        dz = mic(xm[:, 2] - zc, L[2])
        h = np.abs(dz[nn >= 8]).max()
        # salt profiles
        sx = x[~met]
        st = typ[~met]
        sq = q[~met]
        dd = np.abs(mic(sx[:, 2] - zc, L[2])) - h
        for t in prof:
            prof[t] += np.histogram(dd[st == t], EDGES)[0]
        qprof += np.histogram(dd, EDGES, weights=sq)[0]
        nfr += 1
        # F coverage and dissolution
        fx = sx[st == 3]
        mt = typ[met]
        bound = np.zeros(len(xm), bool)
        for k, (ty, rc) in enumerate(RCUT.items()):
            sel = mt == ty
            if sel.any():
                dfm = np.linalg.norm(mic(xm[sel][:, None, :] - fx[None, :, :], L), axis=2)
                bound[np.where(sel)[0]] = (dfm < rc).any(axis=1)
        surface = (np.abs(dz) > h - 3.0)
        diss = nn < 2
        cov.append(bound[surface].mean())
        dis_cr.append(int((diss & (mt == 1)).sum()))
        dis_ni.append(int((diss & (mt == 2)).sum()))
        qcr_s.append(q[met][surface & (mt == 1) & ~diss].mean())
        qni_s.append(q[met][surface & (mt == 2) & ~diss].mean())
        qf_s.append(q[~met][st == 3][np.abs(mic(fx[:, 2] - zc, L[2])) - h < 3.0].mean() if len(fx) else np.nan)
        series.append((t_ps, cov[-1], dis_cr[-1], dis_ni[-1]))
    area = 2 * L[0] * L[1]
    centres = 0.5 * (EDGES[1:] + EDGES[:-1])
    dens = {str(t): (prof[t] / nfr / (area * np.diff(EDGES)) * 1000).tolist() for t in prof}  # nm^-3
    out = dict(frames=nfr, centres_A=centres.tolist(), density_nm3=dens,
               charge_profile_e_per_A3=(qprof / nfr / (area * np.diff(EDGES))).tolist(),
               F_coverage_mean=float(np.mean(cov)), F_coverage_last_quarter=float(np.mean(cov[-len(cov) // 4:])),
               dissolved_Cr_mean=float(np.mean(dis_cr)), dissolved_Ni_mean=float(np.mean(dis_ni)),
               dissolved_Cr_last=int(dis_cr[-1]), dissolved_Ni_last=int(dis_ni[-1]),
               q_surface_Cr=float(np.nanmean(qcr_s)), q_surface_Ni=float(np.nanmean(qni_s)),
               q_F_near_surface=float(np.nanmean(qf_s)), series=series)
    json.dump(out, open(a.out, "w"))
    print(json.dumps({k: v for k, v in out.items() if k not in ("series", "centres_A", "density_nm3", "charge_profile_e_per_A3")}))


if __name__ == "__main__":
    main()
