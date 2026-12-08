"""Identifiability of the pure-Cr LSV fit (referee items 3 and 4).

Two tests on the Chan 2023 1 mV/s polarization curve, with the model of fit_pure_cr_lsv.py:

  multistart  N random starting points (k1, alpha1, E0_1, E_pzc perturbed), the three-stage fit
              from each; reports the optimum reached (branch RMS, alpha1, Tafel slope) so that the
              basin of each optimum is counted instead of argued.
  profile     alpha1 held on a grid and everything else refitted, continued up and down from the
              best fit; the profile of the joint RMS gives an interval for alpha1 (and so for the
              Cr Tafel slope) with a chi-square threshold at the 95 % level, for a closure with no
              double layer and for the PB closure.

  python examples/chan2024_ni20cr_flinak/identifiability_pure_cr.py --closure none --mode multistart --n 12
  python examples/chan2024_ni20cr_flinak/identifiability_pure_cr.py --closure pb --mode profile

Second referee report (major 1): the profile also runs for the FMT and cDFT closures, for the
fluoro-complex species model (--complex) and with a free ohmic resistance (--fit-rs). For a closure
without a saved best fit, give the starting fit with --start-json (the JSON written by
fit_pure_cr_lsv.py), and hold E_pzc with --fix-epzc for the cDFT closures:

  python examples/chan2024_ni20cr_flinak/identifiability_pure_cr.py --closure pb --complex --mode profile \
      --start-json results/bvddft/chan2024/pure_cr_lsv/fit_pb_eps2_contact_complex_lumped3_concentration.json
  python examples/chan2024_ni20cr_flinak/identifiability_pure_cr.py --closure none --fit-rs --mode profile \
      --start-json results/bvddft/chan2024/pure_cr_lsv/fit_none_lumped3_concentration_fitRs.json
"""

import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

import diffrax  # noqa: E402
import equinox as eqx  # noqa: E402,F401
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optimistix as optx  # noqa: E402

jax.config.update("jax_enable_x64", True)

spec = importlib.util.spec_from_file_location("fitmod", HERE / "fit_pure_cr_lsv.py")
fm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fm)

from ionax.bvddft.cell1d import Sweep  # noqa: E402
from ionax.bvddft.electrode import InnerEDL  # noqa: E402


def x_of_alpha(a):
    u = (a - 0.05) / 0.9
    return (np.log(u / (1 - u)) + 2) / 4


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--closure", choices=["none", "pb", "fmt", "ddft"], default="none")
    ap.add_argument("--eps", type=float, default=2.0)
    ap.add_argument("--complex", action="store_true", help="fluoro-complex Frumkin tables")
    ap.add_argument("--fit-rs", action="store_true", help="fit the ohmic resistance (uncorrected curve)")
    ap.add_argument("--rs", type=float, default=0.0, help="fixed ohmic resistance (ohm cm2)")
    ap.add_argument("--fix-epzc", type=float, default=None, help="hold E_pzc at this value (V)")
    ap.add_argument("--start-json", default=None, help="best fit to continue the profile from")
    ap.add_argument("--mode", choices=["multistart", "profile"], required=True)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--maxiter", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--grid-up", type=float, nargs="*", default=[0.6, 0.65])
    ap.add_argument("--grid-dn", type=float, nargs="*", default=[0.5, 0.45, 0.4, 0.3, 0.2, 0.1])
    ap.add_argument("--out", default=str(ROOT / "results/bvddft/chan2024/identifiability"))
    a = ap.parse_args()
    if a.complex:
        fm.TRACE_NAMES, fm.TABLE_TAG = ("CrF4(2-)", "CrF6(3-)"), "_complex"
    fm.FIT_RS, fm.RS_FIXED = a.fit_rs, a.rs
    name = (a.closure + ("" if a.closure in ("none", "pb") and a.eps == 2.0 else f"_eps{a.eps:g}")
            + ("_complex" if a.complex else "")
            + ("_fitRs" if a.fit_rs else (f"_Rs{a.rs:g}" if a.rs else ""))
            + (f"_epzc{a.fix_epzc:.2f}" if a.fix_epzc is not None else ""))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    E_d, i_d, ocp = fm.load_data()
    t_d = jnp.asarray((E_d - fm.E_START) / fm.RATE)
    t_end = float((fm.E_PEAK - fm.E_START) / fm.RATE)
    edl_table = None
    if a.closure != "none":
        edl_table = InnerEDL.from_table(fm.load_table(a.closure, a.eps), fm.TRACE_NAMES, E_pzc=0.9)
    used = set(fm.NAMES) - {"log10_k2", "alpha2"}
    if a.closure == "none" or a.fix_epzc is not None:
        used.discard("E_pzc")
    if not a.fit_rs:
        used.discard("log10_Rs")
    cath = jnp.asarray(E_d < 0.87)
    anod = jnp.asarray(E_d > ocp)
    everything = jnp.ones_like(cath)

    def fit(x_start, names, sel, fixed=()):
        free = jnp.asarray([fm.NAMES.index(n) for n in names if n in used and n not in fixed])

        def residuals(xf, _):
            x = x_start.at[free].set(xf)
            cell = fm.build(x, edl_table, a.closure, "lumped3", "concentration")
            res = cell.simulate(Sweep(jnp.asarray(fm.E_START), jnp.asarray(fm.RATE)), t_end, t_d,
                                rtol=1e-5, atol=1e-8, throw=False, adjoint=diffrax.ForwardMode())
            r = jnp.log10(jnp.maximum(jnp.abs(res.i), 1e-12)) - jnp.log10(np.abs(i_d))
            return jnp.where(sel, r, 0.0)

        sol = optx.least_squares(residuals, optx.LevenbergMarquardt(rtol=1e-6, atol=1e-6), x_start[free],
                                 max_steps=a.maxiter, throw=False)
        x = x_start.at[free].set(sol.value)
        r = np.asarray(residuals(sol.value, None))
        return x, r

    def branch_rms(x):
        cell = fm.build(x, edl_table, a.closure, "lumped3", "concentration")
        res = cell.simulate(Sweep(jnp.asarray(fm.E_START), jnp.asarray(fm.RATE)), t_end, t_d,
                            rtol=1e-5, atol=1e-8, throw=False)
        lm = np.log10(np.maximum(np.abs(np.asarray(res.i)), 1e-12)) - np.log10(np.abs(i_d))
        ca, an = E_d < ocp - 0.015, E_d > ocp + 0.015
        return float(np.sqrt(np.mean(lm[ca] ** 2))), float(np.sqrt(np.mean(lm[an] ** 2))), float(np.sum(lm ** 2))

    def three_stage(x0, fixed=()):
        x, _ = fit(x0, fm.BG, cath, fixed)
        x, _ = fit(x, fm.KIN, anod, fixed)
        x, _ = fit(x, fm.KIN + fm.BG, everything, fixed)
        return x

    def summary(x):
        p = {k: float(v) for k, v in fm.squash(x).items() if k in used}
        rc, ra, ssr = branch_rms(x)
        p["tafel_mV_dec_Cr"] = 1e3 * fm.VT * np.log(10) / ((1 - p["alpha1"]) * 3.0)
        p["R_s_ohm_cm2"] = float(10.0 ** x[fm.NAMES.index("log10_Rs")]) if a.fit_rs else float(a.rs)
        return dict(params=p, rms_cathodic=rc, rms_anodic=ra, ssr=ssr)

    t0 = time.time()
    rng = np.random.default_rng(a.seed)
    rows = []
    if a.mode == "multistart":
        for k in range(a.n):
            x0 = np.array(fm.X0, float)
            x0[fm.NAMES.index("log10_k1")] += rng.uniform(-2, 2)
            x0[fm.NAMES.index("alpha1")] = rng.uniform(-0.5, 1.5)
            x0[fm.NAMES.index("E0_1")] += rng.uniform(-0.3, 0.3)
            if a.closure != "none":
                x0[fm.NAMES.index("E_pzc")] = (rng.uniform(0.3, 1.3) if a.fix_epzc is None else a.fix_epzc)
            x = three_stage(jnp.asarray(x0))
            s = summary(x)
            s["start"] = int(k)
            rows.append(s)
            print(f"[{a.closure}] start {k:2d}: cath {s['rms_cathodic']:.3f}, anod {s['rms_anodic']:.3f}, "
                  f"alpha1 {s['params']['alpha1']:.3f}, slope {s['params']['tafel_mV_dec_Cr']:.0f} mV/dec "
                  f"({time.time() - t0:.0f} s)", flush=True)
    else:
        # best fit from the saved fit of this closure, then continuation in alpha1
        # the saved free fit of "none" sits in the poorer optimum; its better optimum is the restart
        sub = ("multistart/fit_none_lumped3_concentration_startA.json" if a.closure == "none"
               else "fit_pb_eps2_contact_lumped3_concentration.json")
        q = json.load(open(a.start_json or (ROOT / "results/bvddft/chan2024/pure_cr_lsv" / sub)))["params"]
        x0 = np.array(fm.X0, float)
        logit = lambda u: np.log(u / (1 - u))
        for key in ("log10_k1", "E0_1", "log10_ic0", "E_c", "log10_ilim"):
            x0[fm.NAMES.index(key)] = q[key]
        x0[fm.NAMES.index("alpha1")] = x_of_alpha(q["alpha1"])
        x0[fm.NAMES.index("b_c")] = np.log(np.expm1(q["b_c"] - 0.01))
        if "E_pzc" in q and a.closure != "none":
            x0[fm.NAMES.index("E_pzc")] = q["E_pzc"]
        if a.fix_epzc is not None and a.closure != "none":
            x0[fm.NAMES.index("E_pzc")] = a.fix_epzc
        if a.fit_rs and "R_s_ohm_cm2" in q and q["R_s_ohm_cm2"] > 0:
            x0[fm.NAMES.index("log10_Rs")] = np.log10(q["R_s_ohm_cm2"])
        grid_up = [q["alpha1"]] + [v for v in a.grid_up if v > q["alpha1"]]
        grid_dn = [q["alpha1"]] + [v for v in a.grid_dn if v < q["alpha1"]]
        for grid in (grid_up, grid_dn):
            x = jnp.asarray(x0)
            for al in grid:
                x = x.at[fm.NAMES.index("alpha1")].set(x_of_alpha(al))
                x, _ = fit(x, fm.KIN + fm.BG, everything, fixed=("alpha1",))
                s = summary(x)
                s["alpha1_fixed"] = float(al)
                rows.append(s)
                with open(out / f"{a.mode}_{name}.json", "w") as f:
                    json.dump(dict(closure=a.closure, eps=a.eps, complex=a.complex, fit_rs=a.fit_rs, mode=a.mode,
                                   n_points=int(len(E_d)), rows=rows), f, indent=2)
                print(f"[{a.closure}] alpha1 = {al:.3f}: cath {s['rms_cathodic']:.3f}, anod {s['rms_anodic']:.3f}, "
                      f"SSR {s['ssr']:.3f} ({time.time() - t0:.0f} s)", flush=True)
    with open(out / f"{a.mode}_{name}.json", "w") as f:
        json.dump(dict(closure=a.closure, eps=a.eps, complex=a.complex, fit_rs=a.fit_rs, mode=a.mode,
                       n_points=int(len(E_d)), rows=rows), f, indent=2)
    print(f"-> {out / (a.mode + '_' + name + '.json')}")


if __name__ == "__main__":
    main()
