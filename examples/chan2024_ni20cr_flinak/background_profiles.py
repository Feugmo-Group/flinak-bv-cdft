"""Background FLiNaK double layer: density profiles, electrode charge, capacitance, hysteresis.

Second referee report, major 3. The jump of ln F near U = +0.33 V (eps = 2) appears for every trace
species, so it belongs to the four-ion FLiNaK melt itself. In the saved tables sigma(U) crosses zero at
U = +0.35 V and C_d = d sigma / dU peaks there (1.40 F/m2, against 0.52-0.56 F/m2 for -0.5 <= U <= 0).
This script gives what those tables do not:

  profiles    ion density profiles rho_i(z) / rho_i,bulk and the potential psi(z) of the four salt ions at
              chosen U (default: below, at and above the sigma = 0 point), for comparison with the ReaxFF
              interface runs (md/analyze_interface.py) and for a figure of the contact-layer reversal.
  hysteresis  continuation of the steady solution up and down in U with a fine step across the feature
              (default -1.0 to +0.6 V in 0.01 V steps); reports the largest difference in sigma between the
              up and down branches at equal U, so a first-order transition (a loop) can be told from a
              steep but continuous crossover.

The default system is the bare-ion YAML (the four salt ions are identical in the complex YAML).

  python examples/chan2024_ni20cr_flinak/background_profiles.py --eps 2 --mode profiles
  python examples/chan2024_ni20cr_flinak/background_profiles.py --eps 2 --mode hysteresis
  python examples/chan2024_ni20cr_flinak/background_profiles.py --eps 5 --mode hysteresis --lo -1.4 --hi 0.6
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from ionax.bvddft import geometric_grid, units  # noqa: E402
from ionax.bvddft.kinetics import FirstOrder  # noqa: E402
from ionax.bvddft.steady import SteadyModel, solve_steady, warm_of  # noqa: E402
from ionax.bvddft.systems import load_electrolyte  # noqa: E402

CLOSURES = {
    "pb": dict(fmt="none", use_msa=False),
    "fmt": dict(fmt="whitebear", use_msa=False),
    "ddft": dict(fmt="whitebear", use_msa=True, msa="nonlocal"),
}
SALT = ("Li+", "Na+", "K+", "F-")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eps", type=float, default=2.0)
    ap.add_argument("--closure", choices=list(CLOSURES), default="ddft")
    ap.add_argument("--mode", choices=["profiles", "hysteresis"], required=True)
    ap.add_argument("--U", type=float, nargs="*", default=[-0.9, -0.5, 0.0, 0.30, 0.35, 0.40, 0.5, 1.0],
                    help="profiles: potentials (V) at which to save the profiles")
    ap.add_argument("--lo", type=float, default=-1.0, help="hysteresis: lowest U (V)")
    ap.add_argument("--hi", type=float, default=0.6, help="hysteresis: highest U (V)")
    ap.add_argument("--dU", type=float, default=0.01, help="hysteresis: step (V)")
    ap.add_argument("--step", type=float, default=0.05, help="profiles: largest continuation step (V)")
    ap.add_argument("--dz", type=float, default=0.0025)
    ap.add_argument("--config", default="configs/system/flinak_ni20cr.yaml")
    ap.add_argument("--out", default=str(ROOT / "results/bvddft/chan2024/background"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    el = load_electrolyte(ROOT / a.config, eps_r=a.eps)
    g = geometric_grid(1000.0, dz_fine=a.dz, z_fine=2.0, growth=1.1,
                       sigma_max=float(np.max(np.asarray(el.sigma))))
    model = SteadyModel.build(el, g, reacting=el.names.index("Cr3+" if "Cr3+" in el.names else "CrF6(3-)"),
                              dmu_clip=(-500.0, 500.0), rho_cap=1e4, **CLOSURES[a.closure])
    law = FirstOrder(k=jnp.asarray(0.0), rho0=jnp.asarray(0.0))
    salt = [el.names.index(n) for n in SALT]
    tag = f"{a.closure}_eps{a.eps:g}"

    def solve(U, warm):
        s = solve_steady(model, float(U), law, warm=warm, tol=1e-7, max_iter=20000, method="hybrid")
        sigma = -float(jnp.sum(g.w * jnp.sum(el.Z[:, None] * s.rho, axis=0))) * units.QE * 1e18
        return s, sigma

    t0 = time.time()
    s0, sig0 = solve(0.0, None)
    if not bool(s0.converged):
        raise RuntimeError("U = 0 did not converge")
    w0 = warm_of(s0)

    if a.mode == "profiles":
        z = np.asarray(g.z)
        keep = z <= 3.0
        res = {"z_nm": z[keep], "names": np.array(SALT), "U": [], "sigma": [], "converged": []}
        profs, psis = [], []
        for sign in (+1, -1):
            targets = sorted([u for u in a.U if sign * u >= 0], key=lambda u: sign * u)
            w, u_cur = w0, 0.0
            for u in targets:
                n = max(int(np.ceil(abs(u - u_cur) / a.step)), 1) if u != u_cur else 0
                s = None
                for uu in (np.linspace(u_cur, u, n + 1)[1:] if n else [u]):
                    s, sigma = solve(uu, w)
                    w = warm_of(s)
                u_cur = u
                if s is None:
                    s, sigma = solve(u, w)
                profs.append([np.asarray(s.rho[i])[keep] / float(el.rho_b[i]) for i in salt])
                psis.append(np.asarray(s.psi)[keep] * float(el.VT))
                res["U"].append(float(u)); res["sigma"].append(float(sigma)); res["converged"].append(bool(s.converged))
                print(f"[{tag}] U = {u:+.3f} V: sigma = {sigma:+.4f} C/m2, converged {bool(s.converged)} "
                      f"({time.time() - t0:.0f} s)", flush=True)
        order = np.argsort(res["U"])
        np.savez(out / f"profiles_{tag}.npz", z_nm=res["z_nm"], names=res["names"],
                 U=np.asarray(res["U"])[order], sigma=np.asarray(res["sigma"])[order],
                 converged=np.asarray(res["converged"])[order],
                 rho_over_bulk=np.asarray(profs)[order], phi_V=np.asarray(psis)[order])
        print(f"-> {out / ('profiles_' + tag + '.npz')}")
        return

    # hysteresis: 0 -> hi -> 0 and 0 -> lo -> 0, steps of dU
    rows = {"up_branch": [], "down_branch": []}
    for name, stop in (("high", a.hi), ("low", a.lo)):
        sign = 1 if stop > 0 else -1
        Us = np.round(np.arange(0.0, stop + sign * 1e-9, sign * a.dU), 9)
        w, there, back = w0, [], []
        for u in Us:                                   # out
            s, sigma = solve(u, w)
            w = warm_of(s)
            there.append((float(u), sigma, bool(s.converged), int(s.iters)))
        for u in Us[::-1]:                             # and back
            s, sigma = solve(u, w)
            w = warm_of(s)
            back.append((float(u), sigma, bool(s.converged), int(s.iters)))
        back = back[::-1]
        d = np.array([b[1] - t[1] for t, b in zip(there, back)])
        i = int(np.argmax(np.abs(d)))
        rows[name] = {"out": there, "back": back, "max_abs_dsigma_C_m2": float(np.abs(d).max()),
                      "at_U": there[i][0], "n_unconverged": int(sum(not x[2] for x in there + back))}
        print(f"[{tag}] {name} branch to {stop:+.2f} V: max |sigma_out - sigma_back| = "
              f"{np.abs(d).max():.2e} C/m2 at U = {there[i][0]:+.3f} V; unconverged {rows[name]['n_unconverged']} "
              f"({time.time() - t0:.0f} s)", flush=True)
    with open(out / f"hysteresis_{tag}.json", "w") as f:
        json.dump({"eps": a.eps, "closure": a.closure, "dU": a.dU, **{k: v for k, v in rows.items()
                   if k in ("high", "low")}}, f, indent=1)
    print(f"-> {out / ('hysteresis_' + tag + '.json')}")


if __name__ == "__main__":
    main()
