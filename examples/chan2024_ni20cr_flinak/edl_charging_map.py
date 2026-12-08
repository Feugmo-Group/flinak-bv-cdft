"""Charging of the FLiNaK double layer after a potential step, from the time-dependent DDFT (bvddft.transient1d).

The melt (Li+, Na+, K+, F-) starts at equilibrium at the potential of zero charge and the electrode potential is stepped to
U. The density of each ion is followed in space and time; the figure shows, as maps of distance from the wall against
log time, the total number density sum_i rho_i (crowding), the charge density sum_i Z_i rho_i (what charges the wall), and
the single-ion densities at chosen times.

  python edl_charging_map.py --eps 2 --U 0.5
"""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import jax.numpy as jnp  # noqa: E402
import matplotlib  # noqa: E402
import numpy as np  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import SymLogNorm  # noqa: E402

from ionax.bvddft import geometric_grid  # noqa: E402
from ionax.bvddft.kinetics import FirstOrder  # noqa: E402
from ionax.bvddft.steady import SteadyModel, solve_steady  # noqa: E402
from ionax.bvddft.systems import load_electrolyte  # noqa: E402
from ionax.bvddft.transient1d import TransientModel, integrate  # noqa: E402

MELT = ["Li+", "Na+", "K+", "F-"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eps", type=float, default=2.0)
    ap.add_argument("--U", type=float, default=0.5, help="potential step (V) from the potential of zero charge")
    ap.add_argument("--tmin", type=float, default=1e-13)
    ap.add_argument("--tmax", type=float, default=1e-7)
    ap.add_argument("--nt", type=int, default=60)
    ap.add_argument("--dz", type=float, default=0.005)
    ap.add_argument("--L", type=float, default=200.0, help="domain length (nm); the reservoir is held at its bulk density")
    ap.add_argument("--zmax", type=float, default=2.5, help="plot window (nm)")
    ap.add_argument("--out", default=str(ROOT / "results/bvddft/chan2024/edl_charging"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    el = load_electrolyte(ROOT / "configs/system/flinak_ni20cr.yaml", eps_r=a.eps, species=MELT)
    g = geometric_grid(a.L, dz_fine=a.dz, z_fine=2.0, growth=1.1, sigma_max=float(np.max(np.asarray(el.sigma))))
    closure = dict(fmt="whitebear", use_msa=True, msa="nonlocal")
    steady = SteadyModel.build(el, g, reacting=0, dmu_clip=(-500.0, 500.0), rho_cap=1e4, **closure)
    law = FirstOrder(k=jnp.asarray(0.0), rho0=jnp.asarray(0.0))
    s0 = solve_steady(steady, 0.0, law, tol=1e-7, max_iter=20000, method="hybrid")
    print(f"U = 0 start: converged {bool(s0.converged)}, N = {g.N}")
    model = TransientModel(steady)
    ts = np.geomspace(a.tmin, a.tmax, a.nt)
    traj = integrate(model, s0.rho, a.U, law, a.tmax, ts, rtol=1e-5, atol=1e-8, max_steps=400_000, throw=False)
    z = np.asarray(g.z)
    rho = np.asarray(traj.rho)                                    # (T, S, N)
    Z = np.asarray(el.Z)
    rb = np.asarray(el.rho_b)
    tot = rho.sum(axis=1) / rb.sum()
    chg = np.einsum("s,tsn->tn", Z, rho)
    np.savez(out / f"edl_charging_eps{a.eps:g}_U{a.U:+.2f}.npz", t=np.asarray(traj.t), z=z, rho=rho,
             names=np.array(el.names), Z=Z, rho_b=rb)
    print(f"result {traj.stats['result']}, {int(traj.stats['num_steps'])} steps")

    sel = z <= a.zmax
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 7.2))
    ax = axes[0, 0]
    m = ax.pcolormesh(z[sel], np.asarray(traj.t), tot[:, sel], shading="auto", cmap="viridis")
    ax.set_yscale("log"); ax.set_xlabel("distance from the electrode (nm)"); ax.set_ylabel("time (s)")
    ax.set_title(r"total density $\sum_i\rho_i/\sum_i\rho_{i,b}$", fontsize=9)
    fig.colorbar(m, ax=ax)
    ax = axes[0, 1]
    vmax = np.max(np.abs(chg[:, sel]))
    m = ax.pcolormesh(z[sel], np.asarray(traj.t), chg[:, sel], shading="auto", cmap="RdBu_r",
                      norm=SymLogNorm(linthresh=vmax / 100, vmin=-vmax, vmax=vmax))
    ax.set_yscale("log"); ax.set_xlabel("distance from the electrode (nm)"); ax.set_ylabel("time (s)")
    ax.set_title(r"charge density $\sum_i Z_i\rho_i$ (e nm$^{-3}$)", fontsize=9)
    fig.colorbar(m, ax=ax)
    # single-ion profiles at chosen times
    t_pick = [ts[0] * 1e0, 1e-12, 1e-11, 1e-10, a.tmax]
    idx = [int(np.argmin(np.abs(np.log(np.asarray(traj.t)) - np.log(tp)))) for tp in t_pick[1:]]
    for ax, i_sp in zip((axes[1, 0], axes[1, 1]), ((3, 2), (0, 1))):
        for isp in i_sp:
            for k, ti in enumerate(idx):
                ax.plot(z[sel], rho[ti, isp, sel] / rb[isp], color=f"C{isp}", alpha=0.3 + 0.7 * k / (len(idx) - 1),
                        lw=1.0, label=f"{el.names[isp]}" if k == len(idx) - 1 else None)
        ax.set_yscale("symlog", linthresh=0.1); ax.set_xlabel("distance from the electrode (nm)")
        ax.set_ylabel(r"$\rho_i/\rho_{i,b}$"); ax.legend(fontsize=7, frameon=False)
    axes[1, 0].set_title("F$^-$ and K$^+$ at 1, 10, 100 ps and %.0f ns (darker = later)" % (a.tmax * 1e9), fontsize=9)
    axes[1, 1].set_title("Li$^+$ and Na$^+$ (same times)", fontsize=9)
    fig.suptitle(f"FLiNaK, 873 K, $\\varepsilon$ = {a.eps:g}, step to U = {a.U:+.2f} V", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / f"edl_charging_eps{a.eps:g}_U{a.U:+.2f}.png", dpi=150)
    fig.savefig(out / f"edl_charging_eps{a.eps:g}_U{a.U:+.2f}.pdf")
    # electrode charge against time
    q = -np.array([float(np.sum(np.asarray(g.w) * chg[k])) for k in range(len(ts))]) * 1.602176634e-19 * 1e18
    json.dump({"t": np.asarray(traj.t).tolist(), "sigma_C_m2": q.tolist()}, open(out / "sigma_t.json", "w"))
    print("final electrode charge (C/m2):", round(float(q[-1]), 3))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
