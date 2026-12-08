"""Pool analyze_mf.py JSON files of independent runs of one system: prints a Markdown row per run and a pooled row
(mean over runs, standard error over runs; CN distribution averaged over runs).

  python summarize_mf.py --label NiF2 revision/nif2_s*/prod.json
"""
import argparse
import json

import numpy as np


def row(name, d):
    dist = ", ".join(f"{k}: {v:.2f}" for k, v in sorted(d["cn_distribution"].items(), key=lambda x: int(x[0])) if v >= 0.005)
    e = d["exchange"]
    tau = f"{e['tau_exch_ps']:.0f}" if e["tau_exch_ps"] else f"> {e['tau_exch_lower_bound_ps']:.0f}"
    sem = d["cn_block_sem"]
    return (f"| {name} | {d['t_analysed_ps']:.0f} | {d['cn_cut_A']:.2f} | {d['cn_mean']:.2f}"
            f"{'' if sem is None else f' +- {sem:.2f}'} | {d['cn_first_half']:.2f} / {d['cn_second_half']:.2f} | {dist} | "
            f"{d['d_MF_A']:.3f} | {d['sigma_complex_nm']:.3f} | {d['bridging_F_fraction']:.2f} | {d['q_M_mean']:+.2f} | "
            f"{d['residence']['C_continuous_at_tmax']:.2f} | {e['exits']} | {tau} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--label", default="")
    a = ap.parse_args()
    ds = [json.load(open(f)) for f in a.files]
    print("| run | t (ps) | rcut (A) | CN +- block SE | CN 1st/2nd half | CN distribution | d_MF (A) | sigma (nm) "
          "| bridging F | q_M (e) | C_cont(tmax) | exits | tau_exch (ps) |")
    print("|" + "---|" * 13)
    for f, d in zip(a.files, ds):
        print(row(f.split("/")[-2] if "/" in f else f, d))
    if len(ds) > 1:
        def ms(k):
            x = np.array([d[k] for d in ds], float)
            return x.mean(), x.std(ddof=1) / np.sqrt(len(x))
        keys = sorted({int(k) for d in ds for k in d["cn_distribution"]})
        dist = {k: np.mean([d["cn_distribution"].get(str(k), d["cn_distribution"].get(k, 0.0)) for d in ds]) for k in keys}
        cn, d, s, b = ms("cn_mean"), ms("d_MF_A"), ms("sigma_complex_nm"), ms("bridging_F_fraction")
        print(f"| **{a.label} pooled ({len(ds)} runs)** | | | {cn[0]:.2f} +- {cn[1]:.2f} | | "
              + ", ".join(f"{k}: {v:.2f}" for k, v in dist.items() if v >= 0.005)
              + f" | {d[0]:.3f} +- {d[1]:.3f} | {s[0]:.3f} +- {s[1]:.3f} | {b[0]:.2f} +- {b[1]:.2f} | | | | |")


if __name__ == "__main__":
    main()
