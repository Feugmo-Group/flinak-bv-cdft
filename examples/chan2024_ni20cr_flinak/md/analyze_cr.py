"""Cr speciation from the ReaxFF trajectory of in.cr_speciation (dump: id type q x y z, every 0.1 ps).

Reports the Cr-F radial distribution and its first minimum, the coordination-number distribution
(F within the first minimum), the mean Cr-F distance, the Cr charge, the fraction of F bridging two Cr,
and the circumscribed-sphere diameter 2 (d_CrF + r_F-) used for the species model in the paper.

  python analyze_cr.py prod.lammpstrj --skip-ps 25 --out cr_speciation.json

Second referee report (major 4): the output also holds the coordination number in blocks of --block-ps
(a drift shows as a trend across blocks, a converged run as scatter), and the ligand-exchange time of the first
shell from the continuous and the intermittent residence correlation functions C(t) over --tmax-ps, where a
run much shorter than the exchange time cannot have sampled the speciation.
"""

import argparse
import json

import numpy as np

R_F = 0.133  # nm, Shannon F-


def frames(path):
    with open(path) as f:
        while True:
            line = f.readline()
            if not line:
                return
            assert line.startswith("ITEM: TIMESTEP")
            step = int(f.readline())
            f.readline(); n = int(f.readline())
            f.readline(); box = [list(map(float, f.readline().split())) for _ in range(3)]
            f.readline()
            data = np.array([f.readline().split() for _ in range(n)], float)
            yield step, np.array([b[1] - b[0] for b in box]), data


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("traj")
    ap.add_argument("--skip-ps", type=float, default=25.0)
    ap.add_argument("--dt-fs", type=float, default=0.25)
    ap.add_argument("--rmax", type=float, default=6.0)
    ap.add_argument("--out", default="cr_speciation.json")
    ap.add_argument("--block-ps", type=float, default=25.0, help="block length for the coordination-number series")
    ap.add_argument("--frame-ps", type=float, default=0.1, help="time between frames of the dump")
    ap.add_argument("--tmax-ps", type=float, default=20.0, help="longest lag of the residence functions")
    a = ap.parse_args()
    edges = np.linspace(0.8, a.rmax, 261)
    g_sum, nfr = np.zeros(len(edges) - 1), 0
    dist_all, q_cr, qF = [], [], []
    cn_hist = {}
    cn_cut = None
    store = []
    for step, L, d in frames(a.traj):
        if step * a.dt_fs / 1000 < a.skip_ps:
            continue
        store.append((L, d))
    rho_f = None
    for L, d in store:
        cr, f = d[d[:, 1] == 1], d[d[:, 1] == 3]
        dv = (cr[:, None, 3:] - f[None, :, 3:] + L / 2) % L - L / 2
        r = np.linalg.norm(dv, axis=2)
        h, _ = np.histogram(r.ravel(), edges)
        g_sum += h
        nfr += 1
        dist_all.append(r)
        q_cr.append(cr[:, 2])
        qF.append(f[:, 2])
        rho_f = len(f) / np.prod(L)
    shell = 4 / 3 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    ncr = len(store[0][1][store[0][1][:, 1] == 1])
    g = g_sum / (nfr * ncr * shell * rho_f)
    rc = 0.5 * (edges[1:] + edges[:-1])
    pk = np.argmax(g[: np.searchsorted(rc, 3.0)])
    mn = pk + np.argmin(g[pk: np.searchsorted(rc, 4.0)])
    cn_cut = rc[mn]
    cns, bridge, dmean = [], [], []
    for r in dist_all:
        inside = r < cn_cut
        cns.append(inside.sum(axis=1))
        dmean.append(r[inside])
        bridge.append((inside.sum(axis=0) >= 2).sum() / max(inside.any(axis=0).sum(), 1))
    # coordination number in blocks of --block-ps (mean over the Cr ions of each frame)
    per_frame = np.array([c.mean() for c in cns])
    nb = max(int(round(a.block_ps / a.frame_ps)), 1)
    blocks = [float(per_frame[i:i + nb].mean()) for i in range(0, len(per_frame) - nb + 1, nb)]
    # first-shell residence: h[t, cr, f] = F within the cutoff; continuous and intermittent C(t)
    inside_all = np.array([r < cn_cut for r in dist_all])
    kmax = min(int(round(a.tmax_ps / a.frame_ps)), len(inside_all) - 1)
    h0 = inside_all.mean()
    c_int, c_cont, cont = [1.0], [1.0], inside_all.copy()
    for k in range(1, kmax + 1):
        c_int.append(float(np.mean(inside_all[:-k] & inside_all[k:]) / h0))
        cont = cont[:-1] & inside_all[k:]
        c_cont.append(float(cont.mean() / h0))
    lag = np.arange(kmax + 1) * a.frame_ps

    def time_to(c, level):
        c = np.asarray(c)
        i = np.where(c <= level)[0]
        return float(np.interp(level, c[i[0]:i[0] - 1:-1], lag[i[0]:i[0] - 1:-1])) if len(i) else None

    cns = np.concatenate(cns)
    vals, counts = np.unique(cns, return_counts=True)
    d1 = np.concatenate(dmean).mean()
    out = dict(frames=nfr, n_cr=int(ncr), g_peak_A=float(rc[pk]), g_first_min_A=float(cn_cut),
               cn_mean=float(cns.mean()), cn_distribution={int(v): float(c / counts.sum()) for v, c in zip(vals, counts)},
               d_CrF_A=float(d1), q_Cr_mean=float(np.mean(q_cr)), q_Cr_std=float(np.std(q_cr)),
               q_F_mean=float(np.mean(np.concatenate(qF))), bridging_F_fraction=float(np.mean(bridge)),
               sigma_complex_nm=float(2 * (d1 / 10 + R_F)),
               cn_block_means=blocks, block_ps=a.block_ps,
               residence=dict(lag_ps=[float(x) for x in lag], C_continuous=c_cont, C_intermittent=c_int,
                              t_1_over_e_continuous_ps=time_to(c_cont, float(np.exp(-1.0))),
                              t_1_over_e_intermittent_ps=time_to(c_int, float(np.exp(-1.0))),
                              C_continuous_at_tmax=c_cont[-1], C_intermittent_at_tmax=c_int[-1]))
    print(json.dumps(out, indent=1))
    json.dump(out, open(a.out, "w"), indent=1)
    np.savez(a.out.replace(".json", "_rdf.npz"), r=rc, g=g)


if __name__ == "__main__":
    main()
