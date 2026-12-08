"""Cr-F coordination from a CP2K AIMD trajectory (FLiNaKCr-pos-1.xyz): coordination number against time, mean Cr-F
distance, fraction of bridging F, Cr-F RDF, and the diameter sigma = 2 (d_CrF + 0.133 nm) used for the cDFT.

  python analyze_aimd.py run_oct/FLiNaKCr-pos-1.xyz 13.9672 --dt-fs 1.0 --skip-ps 3 --out run_oct/cr_aimd.json

--dt-fs is the time between frames (timestep 0.5 fs, one frame every 2 steps = 1.0 fs). The coordination cutoff is the
first minimum of the Cr-F RDF between 2.3 and 3.2 A, unless --rcut is given.
"""

import argparse
import json

import numpy as np


def frames(path):
    with open(path) as f:
        while True:
            h = f.readline()
            if not h:
                return
            n = int(h)
            f.readline()
            sp, xyz = [], []
            for _ in range(n):
                s, x, y, z = f.readline().split()[:4]
                sp.append(s)
                xyz.append([float(x), float(y), float(z)])
            yield np.array(sp), np.array(xyz)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("xyz")
    ap.add_argument("L", type=float, help="cubic cell edge (Angstrom)")
    ap.add_argument("--dt-fs", type=float, default=1.0)
    ap.add_argument("--skip-ps", type=float, default=3.0)
    ap.add_argument("--rcut", type=float, default=None)
    ap.add_argument("--block-ps", type=float, default=1.0)
    ap.add_argument("--out", default="cr_aimd.json")
    a = ap.parse_args()
    d_all, t = [], []
    for k, (sp, r) in enumerate(frames(a.xyz)):
        time = k * a.dt_fs / 1000
        if time < a.skip_ps:
            continue
        cr, f = r[sp == "Cr"], r[sp == "F"]
        for c in cr:
            dv = f - c
            dv -= a.L * np.round(dv / a.L)
            d_all.append(np.sort(np.linalg.norm(dv, axis=1))[:12])
            t.append(time)
        if not hasattr(main, "F"):
            main.F = []
        main.F.append((time, np.array([np.linalg.norm((f - c) - a.L * np.round((f - c) / a.L), axis=1) for c in cr])))
    d_all, t = np.array(d_all), np.array(t)
    allr = np.concatenate([x[1].ravel() for x in main.F])
    h, e = np.histogram(allr[allr < 4.0], bins=80, range=(1.5, 4.0))
    c = 0.5 * (e[1:] + e[:-1])
    sel = (c > 2.3) & (c < 3.2)
    rcut = a.rcut or float(c[sel][np.argmin(h[sel])])
    cn = (d_all < rcut).sum(axis=1)
    dcr = np.array([d[d < rcut].mean() for d in d_all])
    blocks = [float(cn[(t >= t0) & (t < t0 + a.block_ps)].mean()) for t0 in np.arange(a.skip_ps, t.max(), a.block_ps)
              if ((t >= t0) & (t < t0 + a.block_ps)).any()]
    out = {"frames": int(len(t)), "rcut_A": rcut, "cn_mean": float(cn.mean()), "cn_distribution": {int(k): float((cn == k).mean()) for k in np.unique(cn)},
           "d_CrF_A": float(dcr.mean()), "sigma_complex_nm": float(2 * (dcr.mean() / 10 + 0.133)),
           "cn_block_means": blocks, "block_ps": a.block_ps, "g_hist": {"r_A": c.tolist(), "count": h.tolist()}}
    json.dump(out, open(a.out, "w"), indent=1)
    print({k: v for k, v in out.items() if k != "g_hist"})


if __name__ == "__main__":
    main()
