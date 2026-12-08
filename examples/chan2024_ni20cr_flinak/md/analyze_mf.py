"""First-shell speciation of a metal solute (Cr or Ni) in FLiNaK from a ReaxFF dump (id type q x y z).

Revision (JES referees): a copy of analyze_cr.py that takes the central atom as an option (--center Cr|Ni, types
1|2 of the ReaxFF file order Cr Ni F Li Na K) and adds the error and exchange statistics asked for.

Reported (JSON): M-F g(r), its first peak and first minimum (the CN cutoff unless --rcut is given), the CN
distribution and mean, the CN per ion, block means of --block-ps with the standard error of the mean over blocks,
the mean M-F distance inside the cutoff, the M and F charges, the fraction of first-shell F that bridge two metals,
the number of metal ions linked by a shared F, the F-M-F angle distribution, the complex diameter
sigma = 2 (d_MF + r_F-) with r_F- = 0.133 nm (Shannon), as in analyze_cr.py and the paper, the continuous and
intermittent first-shell residence functions C(t), and a count of ligand exchange events with a hysteresis of
--hyst A (a F leaves when r > rcut + hyst, enters when r < rcut), from which tau_exch = bound pair time / exits.

  python analyze_mf.py prod.lammpstrj --center Ni --skip-ps 25 --block-ps 50 --out ni_speciation.json
"""

import argparse
import json

import numpy as np

R_F = 0.133  # nm, Shannon F-
TYPES = {"Cr": 1, "Ni": 2}
F_TYPE = 3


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
            data = np.array("".join(f.readline() for _ in range(n)).split(), float).reshape(n, -1)
            yield step, np.array([b[1] - b[0] for b in box]), data


def time_to(c, lag, level):
    c = np.asarray(c)
    i = np.where(c <= level)[0]
    if not len(i):
        return None
    j = i[0]
    return float(np.interp(level, [c[j], c[j - 1]], [lag[j], lag[j - 1]]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("traj")
    ap.add_argument("--center", choices=list(TYPES), default="Cr")
    ap.add_argument("--skip-ps", type=float, default=25.0)
    ap.add_argument("--dt-fs", type=float, default=0.25)
    ap.add_argument("--rmax", type=float, default=6.0)
    ap.add_argument("--rcut", type=float, default=None, help="fixed CN cutoff (A); default: first minimum of g(r)")
    ap.add_argument("--hyst", type=float, default=0.3, help="hysteresis for exchange events (A)")
    ap.add_argument("--block-ps", type=float, default=50.0)
    ap.add_argument("--frame-ps", type=float, default=0.1)
    ap.add_argument("--tmax-ps", type=float, default=50.0)
    ap.add_argument("--out", default="mf_speciation.json")
    a = ap.parse_args()
    ct = TYPES[a.center]

    R, Q, QF, ANG_SRC, steps = [], [], [], [], []
    L = rho_f = natoms = None
    for step, L, d in frames(a.traj):
        if step * a.dt_fs / 1000 < a.skip_ps:
            continue
        d = d[np.argsort(d[:, 0])]
        m, f = d[d[:, 1] == ct], d[d[:, 1] == F_TYPE]
        dv = (f[None, :, 3:6] - m[:, None, 3:6] + L / 2) % L - L / 2
        R.append(np.linalg.norm(dv, axis=2).astype(np.float32))
        ANG_SRC.append(dv.astype(np.float32))
        Q.append(m[:, 2]); QF.append(f[:, 2]); steps.append(step)
        rho_f, natoms = len(f) / np.prod(L), len(d)
    R = np.array(R)                       # (T, nM, nF)
    T, nm, nf = R.shape
    edges = np.linspace(0.8, a.rmax, 261)
    rc = 0.5 * (edges[1:] + edges[:-1])
    shell = 4 / 3 * np.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    g = np.histogram(R.ravel(), edges)[0] / (T * nm * shell * rho_f)
    pk = int(np.argmax(g[: np.searchsorted(rc, 3.0)]))
    mn = pk + int(np.argmin(g[pk: np.searchsorted(rc, 4.0)]))
    cut = a.rcut if a.rcut else float(rc[mn])
    inside = R < cut                      # (T, nM, nF)
    cn = inside.sum(axis=2)               # (T, nM)
    vals, counts = np.unique(cn, return_counts=True)
    dsel = R[inside]
    # bridging: F in the first shell of >= 2 metals, over F in any first shell
    nshell = inside.sum(axis=1)           # (T, nF)
    bridge = (nshell >= 2).sum(axis=1) / np.maximum((nshell >= 1).sum(axis=1), 1)
    # metals linked through a shared F (largest cluster size per frame, union-find on nM nodes)
    linked = []
    for t in range(T):
        par = list(range(nm))
        def root(i):
            while par[i] != i:
                i = par[i]
            return i
        for j in np.where(nshell[t] >= 2)[0]:
            ms = np.where(inside[t, :, j])[0]
            for k in ms[1:]:
                par[root(k)] = root(ms[0])
        linked.append(sum(1 for i in range(nm) if sum(root(k) == root(i) for k in range(nm)) > 1))
    # F-M-F angles inside the first shell
    angs = []
    for t in range(0, T, max(T // 2000, 1)):
        for i in range(nm):
            v = ANG_SRC[t][i][inside[t, i]]
            if len(v) < 2:
                continue
            u = v / np.linalg.norm(v, axis=1)[:, None]
            c = np.clip(u @ u.T, -1, 1)
            iu = np.triu_indices(len(u), 1)
            angs.append(np.degrees(np.arccos(c[iu])))
    angs = np.concatenate(angs) if angs else np.array([])
    ah, ae = np.histogram(angs, np.linspace(0, 180, 91))
    # blocks: mean CN over ions and frames of each block; SEM over blocks
    per_frame = cn.mean(axis=1)
    nb = max(int(round(a.block_ps / a.frame_ps)), 1)
    blocks = np.array([per_frame[i:i + nb].mean() for i in range(0, T - nb + 1, nb)])
    sem = float(blocks.std(ddof=1) / np.sqrt(len(blocks))) if len(blocks) > 1 else None
    # residence functions
    kmax = min(int(round(a.tmax_ps / a.frame_ps)), T - 1)
    h0 = inside.mean()
    c_int, c_cont, cont = [1.0], [1.0], inside.copy()
    for k in range(1, kmax + 1):
        c_int.append(float(np.mean(inside[:-k] & inside[k:]) / h0))
        cont = cont[:-1] & inside[k:]
        c_cont.append(float(cont.mean() / h0))
    lag = np.arange(kmax + 1) * a.frame_ps
    # exchange events with hysteresis
    state = inside[0].copy()
    exits = entries = 0
    bound_frames = 0
    for t in range(1, T):
        leave = state & (R[t] > cut + a.hyst)
        enter = (~state) & inside[t]
        exits += int(leave.sum()); entries += int(enter.sum())
        state = (state & ~leave) | enter
        bound_frames += int(state.sum())
    t_bound = bound_frames * a.frame_ps
    out = dict(center=a.center, traj=a.traj, frames=int(T), t_analysed_ps=float(T * a.frame_ps), n_atoms=int(natoms),
               n_M=int(nm), n_F=int(nf), box_A=float(L[0]),
               conc_mol_per_L=float(nm / (np.prod(L) * 1e-27) / 6.02214e23),
               g_peak_A=float(rc[pk]), g_peak_height=float(g[pk]), g_first_min_A=float(rc[mn]), cn_cut_A=cut,
               cn_mean=float(cn.mean()), cn_distribution={int(v): float(c / counts.sum()) for v, c in zip(vals, counts)},
               cn_per_ion=[float(x) for x in cn.mean(axis=0)],
               cn_block_means=[float(x) for x in blocks], block_ps=a.block_ps, cn_block_sem=sem,
               cn_first_half=float(per_frame[: T // 2].mean()), cn_second_half=float(per_frame[T // 2:].mean()),
               d_MF_A=float(dsel.mean()), d_MF_std_A=float(dsel.std()),
               q_M_mean=float(np.mean(Q)), q_M_std=float(np.std(Q)), q_F_mean=float(np.mean(np.concatenate(QF))),
               bridging_F_fraction=float(bridge.mean()), linked_metal_fraction=float(np.mean(linked) / nm),
               angle_FMF_peaks_deg=[float(0.5 * (ae[i] + ae[i + 1])) for i in np.argsort(ah)[::-1][:3]],
               sigma_complex_nm=float(2 * (dsel.mean() / 10 + R_F)),
               exchange=dict(hyst_A=a.hyst, exits=exits, entries=entries, bound_pair_time_ps=t_bound,
                             tau_exch_ps=(t_bound / exits) if exits else None,
                             tau_exch_lower_bound_ps=None if exits else float(T * a.frame_ps)),
               residence=dict(lag_ps=[float(x) for x in lag], C_continuous=c_cont, C_intermittent=c_int,
                              t_1_over_e_continuous_ps=time_to(c_cont, lag, float(np.exp(-1.0))),
                              t_1_over_e_intermittent_ps=time_to(c_int, lag, float(np.exp(-1.0))),
                              C_continuous_at_tmax=c_cont[-1], C_intermittent_at_tmax=c_int[-1]))
    short = {k: v for k, v in out.items() if k not in ("residence", "cn_block_means")}
    short["residence"] = {k: v for k, v in out["residence"].items() if not isinstance(v, list)}
    print(json.dumps(short, indent=1))
    json.dump(out, open(a.out, "w"), indent=1)
    np.savez(a.out.replace(".json", "_rdf.npz"), r=rc, g=g, angle_bins=ae, angle_hist=ah,
             cn_per_frame=per_frame, steps=np.array(steps))


if __name__ == "__main__":
    main()
