"""Fit the pure-Cr 1 mV/s LSV of Chan et al. 2023 per double-layer closure (plan P2.4e / G2b).

Data: data/chan2023/fig4a_lsv_1mVs.csv, the cathodic branch plus the
charge-transfer branch up to the saturation peak (~1.0 V; beyond it the K3CrF6
film controls the current, which is P2.5). Points within 15 mV of the OCP are
dropped (net-current sign change on a log axis).

Model (bvddft.cell1d): Cr -> Cr2+ + 2e (E0_1, k1, alpha1 fitted),
Cr2+ -> Cr3+ + e (E0_2 = 1.013 V fixed, Chan 2023; k2, alpha2 fitted), plus a
lumped cathodic background (Tafel + limit), outer diffusion of Cr2+/Cr3+
(D = 1e-5 cm2/s), and the EDL closure:
  none      plain Butler-Volmer
  pb        Poisson-Boltzmann EDL table (the PNP limit)
  ddft      WB FMT + nonlocal MSA table (eps from --eps), E_pzc fitted

  python examples/chan2024_ni20cr_flinak/fit_pure_cr_lsv.py --closure none
  python examples/chan2024_ni20cr_flinak/fit_pure_cr_lsv.py --closure ddft --eps 2

Ohmic resistance (second referee report, major 1 and 4). The digitised curve is as measured, not
iR-corrected (data/chan2023/PROVENANCE.md), while the Tafel slope of Chan 2023 Table I is. R_s = 0 is the
default of the published fits; --fit-rs fits log10 R_s (ohm cm2) with the kinetics, --rs fixes it:

  python examples/chan2024_ni20cr_flinak/fit_pure_cr_lsv.py --closure none --fit-rs
  python examples/chan2024_ni20cr_flinak/fit_pure_cr_lsv.py --closure none --rs 1.0

Fluoro-complex species model (Frumkin tables of inner_tables.py --tag _complex):

  python examples/chan2024_ni20cr_flinak/fit_pure_cr_lsv.py --closure pb --eps 2 --complex
"""

import argparse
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
import equinox as eqx  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import optimistix as optx  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

jax.config.update("jax_enable_x64", True)

from ionax.bvddft.cell1d import Background, Cell1D, Sweep  # noqa: E402
from ionax.bvddft.electrode import Electrode, InnerEDL, Reaction  # noqa: E402
from ionax.bvddft.inner import FrumkinTable  # noqa: E402
from ionax.bvddft.outer1d import OuterModel, outer_grid  # noqa: E402

VT = 1.380649e-23 * 873.15 / 1.602176634e-19
E_START, RATE, E_PEAK, OCP_GAP = 0.52, 1e-3, 1.0, 0.015


def load_data():
    lines = [ln for ln in open(HERE / "data/chan2023/fig4a_lsv_1mVs.csv") if not ln.startswith("#")]
    cols = lines[0].strip().split(",")
    vals = np.array([[float(v) for v in ln.split(",")] for ln in lines[1:] if ln.strip()])
    d = {c: vals[:, k] for k, c in enumerate(cols)}
    keep = (d["branch"] <= 1) & (d["E_V_K"] <= E_PEAK)
    E, i = d["E_V_K"][keep], d["i_signed_A_cm2"][keep]
    ocp = E[np.argmin(np.abs(i))]
    keep2 = np.abs(E - ocp) > OCP_GAP
    order = np.argsort(E[keep2])
    return E[keep2][order], i[keep2][order], float(ocp)


# species model of the Frumkin tables (set by --complex) and ohmic resistance (set by --rs / --fit-rs)
TRACE_NAMES, TABLE_TAG = ("Cr2+", "Cr3+"), ""
FIT_RS, RS_FIXED = False, 0.0
# form="frumkin" options (three-referee revision): Z of the dissolved species (complex charges with
# --ligand, so the F- ligands come from the reaction plane) and the transition-state excess
Z_TRACE, TS_EXCESS = (2.0, 3.0), True


def load_table(closure, eps, plane="contact"):
    suffix = ("" if plane == "contact" else "_outer") + TABLE_TAG
    f = ROOT / "results/bvddft/chan2024/inner" / f"frumkin_{closure}_eps{eps:g}{suffix}.npz"
    z = np.load(f)
    return FrumkinTable(U=z["U"], F=z["F"], ln_F=np.log(z["F"]), phi_rp=z["phi_rp"],
                        dmu_rp=z["dmu_rp"], sigma=z["sigma"], converged=z["converged"],
                        names=tuple(str(s) for s in z["names"]))


# parameter vector (unconstrained)
NAMES = ["log10_k1", "alpha1", "E0_1", "log10_k2", "alpha2",
         "log10_ic0", "E_c", "b_c", "log10_ilim", "E_pzc", "log10_Rs"]
# starting values from the data: cathodic branch 0.44 -> 0.06 A/cm2 over 0.56 -> 0.8 V
# (b_c ~ 0.12 V natural-log slope), OCP 0.918 V with |i| ~ 1e-2 A/cm2 nearby;
# unconstrained alpha 0 -> 0.5, -0.4 -> ~0.2 (anodic 1 - alpha ~ 0.8)
X0 = np.array([-5.0, -0.4, 0.75, -6.0, 0.0, -1.5, 0.9, -2.0, -0.3, 0.9, 0.0])
KIN = ["log10_k1", "alpha1", "E0_1", "log10_k2", "alpha2", "E_pzc", "log10_Rs"]
BG = ["log10_ic0", "E_c", "b_c", "log10_ilim"]


def squash(x):
    """Map unconstrained x to physical parameters (alphas in (0.05, 0.95), b_c > 0)."""
    p = dict(zip(NAMES, x))
    p["alpha1"] = 0.05 + 0.9 * jax.nn.sigmoid(p["alpha1"] * 4 - 2)
    p["alpha2"] = 0.05 + 0.9 * jax.nn.sigmoid(p["alpha2"] * 4 - 2)
    p["b_c"] = 0.01 + jax.nn.softplus(p["b_c"])
    return p


def build(x, edl_table, closure, mech="lumped3", form="concentration"):
    p = squash(x)
    if mech == "lumped2":   # Cr -> Cr2+ + 2e (n = 2 test, referee 1 major 3)
        rx = (Reaction(ox=0, red=-1, n=2.0, E0=p["E0_1"], log10_k0=p["log10_k1"], alpha=p["alpha1"]),)
    elif mech == "two_step":
        rx = (Reaction(ox=0, red=-1, n=2.0, E0=p["E0_1"], log10_k0=p["log10_k1"], alpha=p["alpha1"]),
              Reaction(ox=1, red=0, n=1.0, E0=jnp.asarray(1.013), log10_k0=p["log10_k2"],
                       alpha=p["alpha2"]))
    else:   # lumped Cr -> Cr3+ + 3e (n alpha_a up to ~2.9: the 54-67 mV/dec of Chan 2023 Table I)
        rx = (Reaction(ox=1, red=-1, n=3.0, E0=p["E0_1"], log10_k0=p["log10_k1"], alpha=p["alpha1"]),)
    outer = OuterModel(grid=outer_grid(1.0, 1e-5, 1.12), D=jnp.array([1e-5, 1e-5]),
                       c_bulk=jnp.array([1e-9, 1e-9]))
    edl = (InnerEDL.none(2) if closure == "none"
           else eqx.tree_at(lambda e: e.E_pzc, edl_table, p["E_pzc"]))
    bg = Background(log10_ic0=p["log10_ic0"], E_c=p["E_c"], b_c=p["b_c"], log10_ilim=p["log10_ilim"])
    return Cell1D(outer=outer, electrode=Electrode(reactions=rx, Z=jnp.array(Z_TRACE), VT=VT,
                                                   form=form, ts_excess=TS_EXCESS),
                  edl=edl, background=bg,
                  R_s=(10.0 ** p["log10_Rs"] if FIT_RS else jnp.asarray(RS_FIXED)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--closure", choices=["none", "pb", "fmt", "ddft"], default="none")
    ap.add_argument("--eps", type=float, default=2.0)
    ap.add_argument("--maxiter", type=int, default=60)
    ap.add_argument("--mech", choices=["lumped3", "lumped2", "two_step"], default="lumped3")
    ap.add_argument("--ligand", action="store_true",
                    help="with --complex and --form frumkin: Z = complex charges, F- ligands taken at the reaction "
                         "plane (direct ligand-assisted transfer); default: Z of the bare ion (transfer, then complexation)")
    ap.add_argument("--no-ts", action="store_true", help="--form frumkin without the transition-state excess (gamma_TS = 1)")
    ap.add_argument("--ilim", type=float, default=None,
                    help="hold the cathodic limiting current at this value (A/cm2) instead of fitting it")
    ap.add_argument("--form", choices=["concentration", "frumkin"], default="concentration",
                    help="how the EDL enters the rate (plan P2.4e decision: concentration primary)")
    ap.add_argument("--plane", choices=["contact", "outer"], default="contact",
                    help="reaction zone at contact or at the first solvation shell (offset sigma_F-)")
    ap.add_argument("--fix-epzc", type=float, default=None,
                    help="hold E_pzc fixed at this value (V) instead of fitting it (profile, review M2)")
    ap.add_argument("--x0-from", default=None,
                    help="start from the physical parameters of a saved fit JSON (multi-start test)")
    ap.add_argument("--rs", type=float, default=0.0,
                    help="fixed ohmic resistance R_s (ohm cm2); the published fits use 0")
    ap.add_argument("--fit-rs", action="store_true",
                    help="fit log10 R_s together with the kinetics (the curve is not iR-corrected)")
    ap.add_argument("--complex", action="store_true",
                    help="Frumkin tables of [CrF4]2- and [CrF6]3- (inner_tables.py --tag _complex) in place of "
                         "bare Cr2+ and Cr3+")
    ap.add_argument("--tag-suffix", default="", help="appended to the output tag")
    ap.add_argument("--x0", default="", help="override unconstrained start values after --x0-from, e.g. log10_k1=-12,E_pzc=1.0")
    ap.add_argument("--out", default=str(ROOT / "results/bvddft/chan2024/pure_cr_lsv"))
    a = ap.parse_args()
    global TRACE_NAMES, TABLE_TAG, FIT_RS, RS_FIXED, Z_TRACE, TS_EXCESS
    if a.complex:
        TRACE_NAMES, TABLE_TAG = ("CrF4(2-)", "CrF6(3-)"), "_complex"
        if a.ligand:
            Z_TRACE = (-2.0, -3.0)
    TS_EXCESS = not a.no_ts
    FIT_RS, RS_FIXED = a.fit_rs, a.rs
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    E_d, i_d, ocp = load_data()
    t_d = jnp.asarray((E_d - E_START) / RATE)
    t_end = float((E_PEAK - E_START) / RATE)
    edl_table = None
    if a.closure != "none":
        edl_table = InnerEDL.from_table(load_table(a.closure, a.eps, a.plane), TRACE_NAMES,
                                        E_pzc=0.9)
    used = set(NAMES)
    if not a.fit_rs:
        used.discard("log10_Rs")
    if a.closure == "none":
        used.discard("E_pzc")
    if a.mech in ("lumped3", "lumped2"):
        used -= {"log10_k2", "alpha2"}
    if a.ilim is not None:
        used.discard("log10_ilim")
    x_init = np.array(X0, float)
    if a.x0_from:
        # invert the squash maps of the saved physical parameters
        q = json.load(open(a.x0_from))["params"]
        logit = lambda u: np.log(u / (1 - u))
        for k in ("log10_k1", "E0_1", "log10_ic0", "E_c", "log10_ilim"):
            x_init[NAMES.index(k)] = q[k]
        x_init[NAMES.index("alpha1")] = (logit((q["alpha1"] - 0.05) / 0.9) + 2) / 4
        x_init[NAMES.index("b_c")] = np.log(np.expm1(q["b_c"] - 0.01))
        if "E_pzc" in q and a.closure != "none":
            x_init[NAMES.index("E_pzc")] = q["E_pzc"]
        # a saved fit has R_s = 0; start the fitted R_s small (0.01 ohm cm2) so the start stays on that optimum
        x_init[NAMES.index("log10_Rs")] = np.log10(max(q.get("R_s_ohm_cm2", 0.0), 1e-2))
    if a.fix_epzc is not None:
        used.discard("E_pzc")
        x_init[NAMES.index("E_pzc")] = a.fix_epzc
    if a.ilim is not None:
        x_init[NAMES.index("log10_ilim")] = np.log10(a.ilim)
    for kv in filter(None, a.x0.split(",")):
        k_, v_ = kv.split("=")
        x_init[NAMES.index(k_)] = float(v_)

    def fit(x_start, names, sel, maxiter):
        """Levenberg-Marquardt on the parameters in ``names`` over the data points ``sel``."""
        free = jnp.asarray([NAMES.index(n) for n in names if n in used])

        def residuals(xf, _):
            x = x_start.at[free].set(xf)
            cell = build(x, edl_table, a.closure, a.mech, a.form)
            res = cell.simulate(Sweep(jnp.asarray(E_START), jnp.asarray(RATE)), t_end, t_d,
                                rtol=1e-5, atol=1e-8, throw=False, adjoint=diffrax.ForwardMode())
            r = jnp.log10(jnp.maximum(jnp.abs(res.i), 1e-12)) - jnp.log10(np.abs(i_d))
            return jnp.where(sel, r, 0.0)

        sol = optx.least_squares(residuals, optx.LevenbergMarquardt(rtol=1e-6, atol=1e-6),
                                 x_start[free], max_steps=maxiter, throw=False)
        x = x_start.at[free].set(sol.value)
        r = residuals(sol.value, None)
        return x, float(jnp.sqrt(jnp.sum(r**2) / jnp.sum(sel))), int(sol.stats["num_steps"])

    t0 = time.time()
    cath = jnp.asarray(E_d < 0.87)
    anod = jnp.asarray(E_d > ocp)
    everything = jnp.ones_like(cath)
    x = jnp.asarray(x_init)
    x, rA, nA = fit(x, BG, cath, a.maxiter)
    print(f"[{a.closure}/{a.mech}] stage A (background, cathodic branch): RMS {rA:.3f} dec, {nA} steps", flush=True)
    x, rB, nB = fit(x, KIN, anod, a.maxiter)
    print(f"[{a.closure}/{a.mech}] stage B (kinetics, anodic branch): RMS {rB:.3f} dec, {nB} steps", flush=True)
    x, rms, nC = fit(x, KIN + BG, everything, a.maxiter)
    print(f"[{a.closure}/{a.mech}] stage C (joint): RMS {rms:.3f} dec, {nC} steps ({time.time() - t0:.0f} s)", flush=True)
    p = {k: float(v) for k, v in squash(x).items() if k in used}
    p["R_s_ohm_cm2"] = float(10.0 ** x[NAMES.index("log10_Rs")]) if a.fit_rs else float(a.rs)
    n1 = 3.0 if a.mech == "lumped3" else 2.0
    # uncertainty (three-referee revision): Gauss-Newton covariance on the free parameters, with the
    # residual variance inflated by (1 + rho1) / (1 - rho1) for the lag-1 autocorrelation rho1 of the
    # residuals along the curve (neighbouring digitised points are not independent)
    free_names = [n for n in KIN + BG if n in used]
    free_idx = jnp.asarray([NAMES.index(n) for n in free_names])

    def resid_all(xf):
        xx = x.at[free_idx].set(xf)
        cell_ = build(xx, edl_table, a.closure, a.mech, a.form)
        res_ = cell_.simulate(Sweep(jnp.asarray(E_START), jnp.asarray(RATE)), t_end, t_d,
                              rtol=1e-5, atol=1e-8, throw=False, adjoint=diffrax.ForwardMode())
        return jnp.log10(jnp.maximum(jnp.abs(res_.i), 1e-12)) - jnp.log10(np.abs(i_d))
    try:
        rv = np.asarray(resid_all(x[free_idx]))
        Jm = np.asarray(jax.jacfwd(resid_all)(x[free_idx]))
        rho1 = float(np.corrcoef(rv[:-1], rv[1:])[0, 1])
        infl = (1 + max(rho1, 0.0)) / (1 - min(max(rho1, 0.0), 0.99))
        s2 = float(np.sum(rv ** 2)) / max(len(rv) - len(free_names), 1)
        JtJ = Jm.T @ Jm
        cov = s2 * infl * np.linalg.pinv(JtJ)
        se = np.sqrt(np.clip(np.diag(cov), 0, None))
        corr = cov / np.outer(np.where(se > 0, se, 1), np.where(se > 0, se, 1))
        unc = {"free": free_names, "se_unconstrained": dict(zip(free_names, se.tolist())),
               "rho1": rho1, "inflation": infl, "s2": s2, "eig_JtJ": np.linalg.eigvalsh(JtJ).tolist(),
               "corr": np.round(corr, 3).tolist()}
        print(f"   uncertainty: rho1 {rho1:.2f}, cond(JtJ) {np.linalg.cond(JtJ):.2e}; se " +
              ", ".join(f"{n}={s:.3g}" for n, s in zip(free_names, se)), flush=True)
    except Exception as exc:   # noqa: BLE001
        unc = {"error": repr(exc)}
    p["tafel_mV_dec_Cr"] = 1e3 * VT * np.log(10) / ((1 - p["alpha1"]) * n1)
    print("   params: " + ", ".join(f"{k}={v:.4g}" for k, v in p.items()), flush=True)

    cell = build(x, edl_table, a.closure, a.mech, a.form)
    fine = cell.simulate(Sweep(jnp.asarray(E_START), jnp.asarray(RATE)), t_end,
                         jnp.linspace(0.0, t_end, 400), rtol=1e-5, atol=1e-8)
    tag = ((a.closure if a.closure == "none" else f"{a.closure}_eps{a.eps:g}_{a.plane}")
           + TABLE_TAG + f"_{a.mech}_{a.form}"
           + (f"_epzc{a.fix_epzc:.2f}" if a.fix_epzc is not None else "")
           + ("_fitRs" if a.fit_rs else (f"_Rs{a.rs:g}" if a.rs else ""))
           + ("_ligand" if (a.ligand and a.complex) else "") + ("_nots" if a.no_ts else "")
           + (f"_ilim{a.ilim:g}" if a.ilim is not None else "") + a.tag_suffix)
    # branch-wise scores (points within 15 mV of the data OCP left out)
    Ef, if_ = np.asarray(fine.E_app), np.asarray(fine.i)
    lm = np.log10(np.maximum(np.abs(np.interp(E_d, Ef, if_)), 1e-12)) - np.log10(np.abs(i_d))
    ca_m, an_m = E_d < ocp - 0.015, E_d > ocp + 0.015
    cross = np.where(np.diff(np.sign(if_)) != 0)[0]
    branch = {"rms_cathodic": float(np.sqrt(np.mean(lm[ca_m] ** 2))), "rms_anodic": float(np.sqrt(np.mean(lm[an_m] ** 2))),
              "zero_crossings": int(len(cross)), "ocp_model": float(Ef[cross[0]]) if len(cross) else None,
              "E_pzc_fixed": a.fix_epzc}
    print(f"   branch-wise: cathodic {branch['rms_cathodic']:.3f}, anodic {branch['rms_anodic']:.3f} dec; "
          f"crossings {branch['zero_crossings']}", flush=True)
    with open(out / f"fit_{tag}.json", "w") as f:
        json.dump({"closure": a.closure, "eps": a.eps, "mech": a.mech, "form": a.form,
                   "plane": a.plane, "rms_decades": rms,
                   "rms_stages": [rA, rB, rms], "params": p, "branchwise": branch,
                   "n_points": int(len(E_d)), "ocp_data": ocp, "uncertainty": unc,
                   "ligand": bool(a.ligand and a.complex), "ts_excess": TS_EXCESS}, f, indent=2)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.semilogx(np.abs(i_d), E_d, "k.", ms=3, label="Chan 2023 Fig. 4a (digitised)")
    ax.semilogx(np.abs(np.asarray(fine.i)), np.asarray(fine.E_app), "r-", label=f"fit: {tag}")
    labs = ("Cr→Cr³⁺ (lumped)",) if a.mech == "lumped3" else ("Cr→Cr²⁺", "Cr²⁺→Cr³⁺")
    ax.semilogx(np.abs(np.asarray(jax.vmap(cell.background)(fine.E))), np.asarray(fine.E_app), ":", lw=1, label="cathodic background")
    for j, lab in enumerate(labs):
        ax.semilogx(np.abs(np.asarray(fine.i_rx[:, j])), np.asarray(fine.E_app), "--", lw=1, label=lab)
    ax.set_xlabel("|i| (A/cm²)"); ax.set_ylabel("E (V vs K⁺/K)"); ax.set_xlim(1e-6, 1)
    ax.set_title(f"pure Cr, 1 mV/s, closure {tag}: RMS {rms:.3f} dec"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / f"fit_{tag}.png", dpi=140)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
