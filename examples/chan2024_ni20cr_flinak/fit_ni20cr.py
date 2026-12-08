"""Ni20Cr in FLiNaK: fit on +1.75/+2.10 V, blind prediction at +1.90 V (plan P2.6, G2).

Data (Chan et al. 2024, digitised in data/chan2024/): cumulative charge Q(t)
(Fig 12) at +1.75, +1.90, +2.10 V vs K+/K, and the dealloyed depths (Table II).

Model per double-layer closure (bvddft.cell1d):
  * Cr -> Cr3+ + 3e (lumped; alpha from the closure's pure-Cr LSV fit, k0/E0 as
    well, plus a fitted alloy offset d_log10_kCr),
  * Ni -> Ni2+ + 2e with a fitted NiF2 solubility at the surface (the anodic term shuts
    off as the outer Ni2+ surface concentration reaches it: sqrt-t transport-limited), log10 k_Ni fitted, alpha_Ni fitted, E0_Ni fitted with a prior 2.01 +/- 0.10 V from
    E(Ni/Ni2+) = 1.75 V at 1e-3 M, Chan 2024),
  * alloy-side Cr supply (AlloyDiffusion, effective D_s fitted: Stage I, solid diffusion),
  * Stage II percolation dealloying front above a fitted critical potential E_crit,
    limited by transport through the melt-filled pores (log10 D_p fitted), with a
    fitted incubation length h_min (constant rate until the porous layer reaches it),
  * K3CrF6 salt film (parameters from the pure-Cr film fit),
  * EDL table for Cr3+/Ni2+ with E_pzc fitted (closures pb/ddft),
  * R_s = 1 ohm cm2 (Table S6 at early times); --rs-table uses R_s(t) of Table S6 instead (at +2.10 V
    it rises from 0.8 to 15-40 ohm cm2 after 5 ks; R_s is 0.5-0.9 ohm cm2 throughout at +1.75/+1.90 V).
Fit: log10 Q(t) at +1.75 and +2.10 V (log-spaced samples 1 s-10 ks).
Blind prediction: Q(t) at +1.90 V, and the Cr-removed depth vs Table II.

  python examples/chan2024_ni20cr_flinak/fit_ni20cr.py --closure none
  python examples/chan2024_ni20cr_flinak/fit_ni20cr.py --closure ddft --eps 2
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
sys.path.insert(0, str(HERE))

import diffrax  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import optimistix as optx  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

jax.config.update("jax_enable_x64", True)

import fit_pure_cr_lsv as L  # noqa: E402
from ionax.bvddft.cell1d import AlloyDiffusion, Background, Cell1D, Film, Front, Hold  # noqa: E402
from ionax.bvddft.electrode import C0, Electrode, InnerEDL, Reaction, frumkin_factor  # noqa: E402
from ionax.bvddft.outer1d import OuterModel, outer_grid  # noqa: E402

D24 = HERE / "data/chan2024"
FARADAY = 96485.33212
C_CR0 = 0.034            # mol Cr / cm^3 in Ni20Cr (0.2 x 8.9 g/cm3 / 52.0 g/mol; = Chan 2024's c_dep)
E0_NI = 2.01             # V vs K+/K at 1 M (1.75 V at 1e-3 M, Chan 2024): prior centre of
E0_NI_SD = 0.10          # the fitted E0_Ni (fluoride complexation and the alloy's Ni activity
                         # shift the effective value; 1 sd = 0.1 V)
POTENTIALS = {"fit": (1.75, 2.10), "predict": (1.90,)}
NAMES = ["d_log10_kCr", "log10_kNi", "alphaNi", "log10_Ds", "E_pzc", "log10_Dp", "E_crit",
         "log10_hmin", "log10_csatNi", "E0_Ni", "log10_ic"]
X0 = np.array([0.0, -8.0, 0.0, -13.0, 1.8, -6.0, 1.82, -4.3, -3.0, 2.01, -4.0])


def read_csv(name):
    lines = [ln for ln in open(D24 / name) if not ln.startswith("#")]
    cols = lines[0].strip().split(",")
    vals = np.array([[float(v) for v in ln.split(",")] for ln in lines[1:] if ln.strip()])
    return {c: vals[:, k] for k, c in enumerate(cols)}


def q_data(E):
    d = read_csv(f"fig12_Q_{E:.2f}V.csv".replace(".", "p", 1))
    t, Q = d["t_s"], d["Q_C_cm2"]
    ts = np.geomspace(max(t.min(), 1.0), min(t.max(), 1e4), 40)
    return ts, np.interp(np.log(ts), np.log(t), Q)


# Internal Ni area of the dealloyed layer (--ni-area): S_v = 4 phi_s / lambda with the
# ligament width lambda measured at each hold potential (Chan 2024 Table II) and solid
# fraction phi_s = 0.8; no fitted parameter.
NI_AREA = False
# width of the smooth step s(E) of the Stage II front at E_crit (V); --step-mV changes it
STEP_W = 0.01
# R_s(t) of Chan 2024 Table S6 (--rs-table): {E: (t [s], R_s [ohm cm2])}; None keeps R_s = 1 ohm cm2
RS_TABLE = None
# constant R_s (ohm cm2) used when --rs-table is not set (--rs)
RS_FIXED = 1.0


def load_rs_table(factor=1.0):
    d = read_csv("tableS6_rct_rs_vs_time.csv")
    tab = {}
    for E in (1.75, 1.90, 2.10):
        m = np.abs(d["E_V_vs_KK"] - E) < 1e-6
        tab[E] = (np.asarray(d["t_s"][m]), factor * np.asarray(d["R_s_ohm_cm2"][m]))
    return tab


def rs_of(E, t):
    """R_s at hold potential E (V) and time t: 1 ohm cm2 unless --rs-table is set."""
    if RS_TABLE is None:
        return RS_FIXED
    ts, rs = RS_TABLE[min(RS_TABLE, key=lambda e: abs(e - float(E)))]
    return jnp.interp(t, jnp.asarray(ts), jnp.asarray(rs))


# Ni2+ Frumkin factor of the closure in the reduced model (--lsv-json with a closure):
# the Nernst cap on the outer surface concentration becomes c_eq / F_Ni(E - E_pzc)
NI_EDL = None
TRACE_NAMES, TABLE_TAG = ("Cr2+", "Cr3+", "Ni2+"), ""
# rate-law form (three-referee revision): "concentration" (Eq. 4 of the submitted paper, the double layer
# only in the back term) or "frumkin" (consistent generalized BV: factor D(U) on the whole Ni rate, Nernst
# cap at the bulk value); Z of the Ni species (complex charge with --ligand); transition-state excess
FORM, Z_TRACE, TS_EXCESS = "concentration", (2.0, 3.0, 2.0), True
# constant cathodic current at the +1.75 V hold (--cathodic, fitted), decaying 115 mV/dec above it
CATHODIC = False


def load_table(closure, eps):
    """Frumkin table of the species model selected by --complex (contact plane)."""
    if not TABLE_TAG:
        return L.load_table(closure, eps)
    z = np.load(ROOT / "results/bvddft/chan2024/inner" / f"frumkin_{closure}_eps{eps:g}{TABLE_TAG}.npz")
    return L.FrumkinTable(U=z["U"], F=z["F"], ln_F=np.log(z["F"]), phi_rp=z["phi_rp"], dmu_rp=z["dmu_rp"],
                          sigma=z["sigma"], converged=z["converged"], names=tuple(str(n) for n in z["names"]))
LAMBDA_UM = {1.75: 0.29, 1.90: 0.95, 2.10: 8.99}
PHI_S = 0.8


def area_Sv(E):
    """Specific internal surface [1/cm] at hold potential E (log-interpolated in lambda)."""
    if not NI_AREA:
        return 0.0
    Es = np.array(sorted(LAMBDA_UM)); lam = np.array([LAMBDA_UM[e] for e in Es])
    lam_E = 10.0 ** np.interp(float(E), Es, np.log10(lam))
    return 4.0 * PHI_S / (lam_E * 1e-4)


def build(x, kin, film_p, edl, closure, film_limits_ni=False, Sv=0.0, E_hold=None):
    p = dict(zip(NAMES, x))
    alpha_ni = 0.05 + 0.9 * jax.nn.sigmoid(p["alphaNi"] * 4 - 2)
    rx = (Reaction(ox=1, red=-1, n=3.0, E0=jnp.asarray(kin["E0_1"]),
                   log10_k0=jnp.asarray(kin["log10_k1"]) + p["d_log10_kCr"],
                   alpha=jnp.asarray(kin["alpha1"])),
          Reaction(ox=2, red=-1, n=2.0, E0=p["E0_Ni"], log10_k0=p["log10_kNi"],
                   alpha=alpha_ni, log10_csat=p["log10_csatNi"]))
    outer = OuterModel(grid=outer_grid(1.0, 1e-5, 1.12), D=jnp.full(3, 1e-5),
                       c_bulk=jnp.array([2.5e-8, 1e-9, 8.4e-8]))     # Chan 2024 Table S1 traces
    # Outer K3CrF6 film (P2.5 parameters). With the front it needs the bracketed iR
    # solve below (plain Newton left E noisy and stalled the holds once the film formed).
    # It stores the Cr the melt cannot carry; it does not change the Stage II current.
    # film_limits_ni: the film also limits Ni dissolution (a mixed K-Cr-Ni-F film).
    film = Film(ion=1, c_sat=jnp.asarray(5.06e-5), log10_kp=jnp.asarray(film_p.get("log10_kp", -0.81)),
                log10_Df=jnp.asarray(film_p.get("log10_Df", -4.04)), Vm=jnp.asarray(283.28 / 2.66),
                porosity=jnp.asarray(0.5), limit_ions=(2,) if film_limits_ni else ())
    alloy = AlloyDiffusion(grid=outer_grid(3e-3, 1e-9, 1.12), c0=jnp.asarray(C_CR0),
                           log10_Ds=p["log10_Ds"], ion=1)
    e = InnerEDL.none(3) if closure == "none" else InnerEDL(
        U=edl.U, phi_rp=edl.phi_rp, dmu_rp=edl.dmu_rp, ln_F=edl.ln_F, E_pzc=p["E_pzc"])
    # Stage II percolation dealloying front (h ~ sqrt(t) above E_crit), Chan 2024
    front = Front(ion=1, c_dep=jnp.asarray(C_CR0), log10_Dp=p["log10_Dp"], c_sat=jnp.asarray(5.06e-5),
                  mode="percolation", E_crit=p["E_crit"], E_width=STEP_W, h_min=10.0 ** p["log10_hmin"],
                  area_Sv=jnp.asarray(Sv), area_ions=(2,) if Sv else ())
    rs_kw = {}
    if RS_TABLE is not None and E_hold is not None:
        ts_r, rs_r = RS_TABLE[min(RS_TABLE, key=lambda e: abs(e - float(E_hold)))]
        rs_kw = dict(Rs_t=jnp.asarray(ts_r), Rs_v=jnp.asarray(rs_r))
    return Cell1D(outer=outer, electrode=Electrode(reactions=rx, Z=jnp.array(Z_TRACE),
                                                   VT=L.VT, form=FORM, ts_excess=TS_EXCESS),
                  edl=e, background=Background.off(), R_s=jnp.asarray(RS_FIXED),
                  film=film, alloy=alloy, front=front, E_bisect_steps=32, E_newton_iters=2, **rs_kw)


def charge(cell, E, ts):
    """Q(t) at the sample times ts (cumulative trapezoid on a dense log grid)."""
    tt = jnp.concatenate([jnp.zeros(1), jnp.geomspace(1e-3, float(ts[-1]), 400)])
    res = cell.simulate(Hold(jnp.asarray(E)), float(ts[-1]), tt, rtol=1e-5, atol=1e-8,
                        throw=False, adjoint=diffrax.ForwardMode(), solver="kvaerno3")
    Q = jnp.concatenate([jnp.zeros(1), jnp.cumsum(0.5 * (res.i[1:] + res.i[:-1]) * jnp.diff(tt))])
    return jnp.interp(jnp.log(jnp.asarray(ts)), jnp.log(jnp.maximum(tt, 1e-12)), Q), res


def reduced_Q(x, E, t):
    """Asymptotic (reduced) solution of the full model for a hold at E: charge Q(t) [C/cm2].

    Stage I solid-side Cottrell Cr + Stage II percolation front (sqrt t above E_crit) + Ni
    Tafel kinetics, with the iR drop by fixed-point iteration. Cr back reactions and the
    double layer drop out at these potentials (Cr is 0.8-1.1 V anodic of E0): the
    closures are indistinguishable here, which the full-model check below verifies.
    """
    p = dict(zip(NAMES, x))
    f = 1.0 / L.VT
    Ds, Dp = 10.0 ** p["log10_Ds"], 10.0 ** p["log10_Dp"]
    alpha_ni = 0.05 + 0.9 * jax.nn.sigmoid(p["alphaNi"] * 4 - 2)
    c_sat = 5.06e-5
    R_s = rs_of(E, t)
    hm = 10.0 ** p["log10_hmin"]

    def q_sat(Ee):
        """Transport charge of Ni2+ into a stagnant melt (D = 1e-5 cm2/s, as the outer model)
        with the surface concentration capped at c_lim = smooth min(c_eq(E), c_sat): the
        Nernst concentration c_eq = C0 exp(2f(E - E0_Ni)) (back reaction; 1e-6 mol/cm3 at
        +1.75 V) and the NiF2 solubility. Q = 2 * 2F c_lim sqrt(D t / pi)."""
        c_eq = C0 * jnp.exp(2 * f * (Ee - p["E0_Ni"]))
        if NI_EDL is not None and FORM == "concentration":
            c_eq = c_eq * jnp.exp(-NI_EDL.ln_F_at(Ee)[2])
        c_lim = 1.0 / (1.0 / c_eq + 1.0 / 10.0 ** p["log10_csatNi"])
        return 2 * 2 * FARADAY * c_lim * jnp.sqrt(1e-5 * t / jnp.pi)

    def front_h(a, t):
        """Solve h' = a / sqrt(h^2 + hm^2), h(0) = 0:  h sqrt(h^2+hm^2) + hm^2 asinh(h/hm) = 2 a t."""
        def newton(_, h):   # fori_loop, not a Python loop: keeps the XLA graph small
            g = h * jnp.sqrt(h**2 + hm**2) + hm**2 * jnp.arcsinh(h / hm) - 2 * a * t
            return jnp.maximum(h - g / (2 * jnp.sqrt(h**2 + hm**2)), 0.0)
        return jax.lax.fori_loop(0, 30, newton, jnp.minimum(a * t / hm, jnp.sqrt(2 * a * t)))

    def ni(Ee):
        i = 2 * FARADAY * 10.0 ** p["log10_kNi"] * jnp.exp((1 - alpha_ni) * 2 * f * (Ee - p["E0_Ni"]))
        if NI_EDL is not None and FORM == "frumkin":
            i = i * frumkin_factor(NI_EDL, Ee, 2, Z_TRACE[2], 2.0, alpha_ni, L.VT, TS_EXCESS)
        return i

    i_I = 3 * FARADAY * C_CR0 * jnp.sqrt(Ds / (jnp.pi * t))
    Sv = area_Sv(E)

    def ir_step(_, Eeff):
        a = jax.nn.sigmoid((Eeff - p["E_crit"]) / STEP_W) * Dp * c_sat / C_CR0
        h = front_h(a, t)
        i_F = 3 * FARADAY * C_CR0 * a / jnp.sqrt(h**2 + hm**2)
        i_Ni = 1.0 / (1.0 / (ni(Eeff) * (1.0 + Sv * h)) + 1.0 / (0.5 * q_sat(Eeff) / t))   # kinetics (x area) in series with transport
        return E - (i_I + i_F + i_Ni) * R_s

    Eeff = jax.lax.fori_loop(0, 4, ir_step, E * jnp.ones_like(t))
    # (the cathodic current of --cathodic is small next to the anodic one in the iR term and is left out there)
    a = jax.nn.sigmoid((Eeff - p["E_crit"]) / STEP_W) * Dp * c_sat / C_CR0
    h = front_h(a, t)
    Q_I = 3 * FARADAY * C_CR0 * 2 * jnp.sqrt(Ds * t / jnp.pi)
    Q_F = 3 * FARADAY * C_CR0 * h
    # kinetic charge on the internal area: integral of (1 + S_v h) dt = t (1 + 2/3 S_v h) for h ~ sqrt t
    Q_Ni = 1.0 / (1.0 / (ni(Eeff) * t * (1.0 + 2.0 / 3.0 * Sv * h)) + 1.0 / q_sat(Eeff))
    Q_c = (10.0 ** p["log10_ic"] * jnp.exp(-(E - 1.75) * jnp.log(10.0) / 0.115) * t) if CATHODIC else 0.0 * t
    return Q_I + Q_F + Q_Ni - Q_c, {"Q_I": Q_I, "Q_front": Q_F, "Q_Ni": Q_Ni, "h_um": h * 1e4, "Q_cath": Q_c}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--closure", choices=["none", "pb", "fmt", "ddft"], default="none")
    ap.add_argument("--eps", type=float, default=2.0)
    ap.add_argument("--maxiter", type=int, default=200)
    ap.add_argument("--no-full", action="store_true", help="skip the full-model verification")
    ap.add_argument("--ni-from-pure", action="store_true",
                    help="fix the Ni kinetics from the pure-Ni LSV fit (fit_pure_ni_lsv.py), with the "
                         "alloy Ni activity a_Ni = 0.8; fit only D_s, D_p, E_crit, h_min")
    ap.add_argument("--ni-area", action="store_true",
                    help="Ni dissolves on the internal area 1 + S_v h of the dealloyed layer, "
                         "S_v = 4 phi_s / lambda from the measured ligament width (no new parameter)")
    ap.add_argument("--complex", action="store_true",
                    help="Frumkin tables of the fluoro-complex species model ([CrF4]2-, [CrF6]3-, [NiF4]2-) "
                         "(inner_tables.py --tag _complex) in place of the bare-ion tables")
    ap.add_argument("--out", default=str(ROOT / "results/bvddft/chan2024/ni20cr"), help="output directory")
    ap.add_argument("--step-mV", type=float, default=10.0,
                    help="width of the smooth step of the Stage II front at E_crit (mV); E_crit and its standard "
                         "error depend on it, since the +1.75 V depth is the only datum below the step")
    ap.add_argument("--rs-table", action="store_true",
                    help="R_s(t) from Table S6 of Chan 2024 (tableS6_rct_rs_vs_time.csv) at each hold "
                         "potential, instead of the constant 1 ohm cm2; at +2.10 V it rises to 15-40 ohm cm2")
    ap.add_argument("--rs-factor", type=float, default=1.0,
                    help="scale the Table S6 R_s (sensitivity to the scatter of the EEC fits)")
    ap.add_argument("--rs", type=float, default=1.0, help="constant R_s (ohm cm2) when --rs-table is not set")
    ap.add_argument("--csat", type=float, default=None,
                    help="hold the NiF2 solubility at this value (mol/cm3) instead of fitting it")
    ap.add_argument("--table-tag", default="_complex",
                    help="file-name suffix of the complex Frumkin tables used with --complex, e.g. _complex_thin "
                         "for the value at contact (inner_tables.py --Delta 0.05)")
    ap.add_argument("--lsv-json", default=None,
                    help="pure-Cr fit to take the Cr kinetics and E_pzc from (e.g. the E_pzc-profile "
                         "optimum of a closure); with a closure, its Ni2+ Frumkin factor enters the fit")
    ap.add_argument("--form", choices=["concentration", "frumkin"], default="concentration",
                    help="rate law: concentration (submitted Eq. 4) or frumkin (consistent generalized BV)")
    ap.add_argument("--ligand", action="store_true", help="with --complex --form frumkin: Z = complex charge")
    ap.add_argument("--no-ts", action="store_true", help="--form frumkin without the transition-state excess")
    ap.add_argument("--epzc", type=float, default=None,
                    help="E_pzc of the Ni2+ factor in the reduced fit (V); default: from --lsv-json")
    ap.add_argument("--cathodic", action="store_true",
                    help="fit a constant cathodic current at +1.75 V (decaying 115 mV/dec above), referee 1 major 1")
    ap.add_argument("--tag-suffix", default="")
    ap.add_argument("--e0ni", type=float, default=None,
                    help="prior centre of E0_Ni (V, 1 M); e.g. 1.58 from Lichtenstein 2023 (823 K, x-scale 1.718 V)")
    ap.add_argument("--q-holds", default="1.75,2.10",
                    help="holds whose charge Q(t) enters the fit (the depths of +1.75 and +2.10 V always do); "
                         "'1.75' leaves out the +2.10 V charge, which is mostly not metal dissolution (mass balance)")
    ap.add_argument("--x0", default="", help="override start values, e.g. log10_kNi=-14,alphaNi=0.5 (unconstrained)")
    a = ap.parse_args()
    global E0_NI
    if a.e0ni is not None:
        E0_NI = a.e0ni
        X0[NAMES.index("E0_Ni")] = a.e0ni
    global NI_AREA, NI_EDL, TRACE_NAMES, TABLE_TAG, RS_TABLE, STEP_W, RS_FIXED, FORM, Z_TRACE, TS_EXCESS, CATHODIC
    FORM, TS_EXCESS, CATHODIC = a.form, not a.no_ts, a.cathodic
    STEP_W = a.step_mV * 1e-3
    RS_FIXED = a.rs
    if a.rs_table:
        RS_TABLE = load_rs_table(a.rs_factor)
    if a.complex:
        TRACE_NAMES, TABLE_TAG = ("CrF4(2-)", "CrF6(3-)", "NiF4(2-)"), a.table_tag
        if a.ligand:
            Z_TRACE = (-2.0, -3.0, -2.0)
    NI_AREA = a.ni_area
    lsv_override, epzc_override = None, None
    if a.lsv_json:
        lsv_override = json.load(open(a.lsv_json))
        epzc_override = lsv_override["params"].get(
            "E_pzc", (lsv_override.get("branchwise") or {}).get("E_pzc_fixed"))
    if a.epzc is not None:
        epzc_override = a.epzc
    if a.closure != "none" and epzc_override is not None:
        NI_EDL = InnerEDL.from_table(load_table(a.closure, a.eps), TRACE_NAMES,
                                     E_pzc=float(epzc_override))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = a.closure if a.closure == "none" else f"{a.closure}_eps{a.eps:g}_contact"
    if (a.lsv_json or a.epzc is not None) and a.closure != "none":
        tag += f"_epzc{float(epzc_override):.2f}_edlfit"
    tag += a.table_tag if a.complex else ""
    tag += (f"_Rst{a.rs_factor:g}" if a.rs_factor != 1.0 else "_Rst") if a.rs_table else ""
    tag += f"_Rs{a.rs:g}" if (a.rs != 1.0 and not a.rs_table) else ""
    tag += f"_step{a.step_mV:g}mV" if a.step_mV != 10.0 else ""
    tag += ("_frumkin" + ("_ligand" if (a.ligand and a.complex) else "") + ("_nots" if a.no_ts else "")
            if a.form == "frumkin" else "")
    tag += "_cath" if a.cathodic else ""
    tag += a.tag_suffix
    data = {E: q_data(E) for E in POTENTIALS["fit"] + POTENTIALS["predict"]}
    Q_HOLDS = tuple(float(s) for s in a.q_holds.split(","))
    if Q_HOLDS != (1.75, 2.10):
        tag += "_q" + "_".join(f"{e:.2f}" for e in Q_HOLDS)
    depth = read_csv("table2_depth_ligament.csv")
    free = ["log10_kNi", "alphaNi", "log10_Ds", "log10_Dp", "E_crit", "log10_hmin", "log10_csatNi", "E0_Ni"]
    if a.cathodic:
        free = free + ["log10_ic"]
    x0 = np.array(X0, float)
    for kv in filter(None, a.x0.split(",")):
        k_, v_ = kv.split("=")
        x0[NAMES.index(k_)] = float(v_)
    if a.ni_from_pure:
        # Ni kinetics from pure Ni (independent data): the alloy changes only the metal
        # activity, a_Ni = x_Ni = 0.8 (ideal), which in the concentration form is
        # k0' = k0 a^alpha and E0' = E0 - (V_T/2) ln a (as for the ligand factor of Cu).
        pn = json.load(open(ROOT / "results/bvddft/chan2024/pure_ni_lsv/fit_pure_ni.json"))
        pp, A_NI = pn["params"], 0.8
        x0[NAMES.index("alphaNi")] = pp["alphaNi"]                     # same sigmoid map
        x0[NAMES.index("log10_kNi")] = pp["log10_kNi"] + pp["alpha_phys"] * np.log10(A_NI)
        x0[NAMES.index("E0_Ni")] = pp["E0_Ni"] - L.VT / 2 * np.log(A_NI)
        x0[NAMES.index("log10_csatNi")] = pp["log10_csatNi"]
        free = ["log10_Ds", "log10_Dp", "E_crit", "log10_hmin"] + (["log10_ic"] if a.cathodic else [])
        tag = tag + "_niPure" + ("_area" if a.ni_area else "")
    if a.csat is not None:
        x0[NAMES.index("log10_csatNi")] = np.log10(a.csat)
        free = [n for n in free if n != "log10_csatNi"]
        tag += f"_csat{a.csat:g}"
    idx = jnp.asarray([NAMES.index(n) for n in free])
    x0 = jnp.asarray(x0)

    # 1. reduced fit on +1.75 / +2.10 V: log Q(t), plus the measured dealloyed depths
    #    (Table II), which separate Cr (depth) from Ni (charge); Stage I D_s carries a
    #    log-space prior at Chan 2024's effective D_Cr (9.25e-15 cm2/s, +/- 1 decade)
    w_depth, D_eff_prior = 5.0, np.log10(9.25e-15)

    def model_depth_um(x, E, t_end):
        Qr, parts = reduced_Q(x, E, jnp.asarray([t_end]))
        return (parts["Q_I"][0] / (3 * FARADAY * C_CR0)) * 1e4 + parts["h_um"][0]

    def residuals(xf, _):
        x = x0.at[idx].set(xf)
        r = [jnp.log10(jnp.maximum(reduced_Q(x, E, jnp.asarray(data[E][0]))[0], 1e-6)) - np.log10(data[E][1])
             for E in Q_HOLDS]
        for E in POTENTIALS["fit"]:
            k = int(np.argmin(np.abs(depth["E_V_vs_KK"] - E)))
            r.append(w_depth * jnp.atleast_1d(jnp.log10(model_depth_um(x, E, 1e4) / depth["w_layer_um"][k])))
        r.append(jnp.atleast_1d(x[NAMES.index("log10_Ds")] - D_eff_prior))
        r.append(jnp.atleast_1d((x[NAMES.index("E0_Ni")] - E0_NI) / E0_NI_SD))
        return jnp.concatenate(r)

    t0 = time.time()
    sol = optx.least_squares(residuals, optx.LevenbergMarquardt(rtol=1e-8, atol=1e-8), x0[idx],
                             max_steps=a.maxiter, throw=False)
    x = x0.at[idx].set(sol.value)
    n_q = sum(len(data[E][0]) for E in Q_HOLDS)
    rms_fit = float(jnp.sqrt(jnp.mean(residuals(sol.value, None)[:n_q] ** 2)))
    params = {n: float(v) for n, v in zip(NAMES, x)}
    params["alphaNi_physical"] = float(0.05 + 0.9 * jax.nn.sigmoid(x[NAMES.index("alphaNi")] * 4 - 2))
    print(f"[reduced] fit on +1.75/+2.10 V: RMS {rms_fit:.3f} dec in log Q ({time.time() - t0:.1f} s); "
          + ", ".join(f"{k}={v:.4g}" for k, v in params.items()), flush=True)
    summary = {"closure": a.closure, "eps": a.eps, "params": params, "rms_fit_logQ_reduced": rms_fit,
               "potentials": {}}

    # parameter uncertainty (Gauss-Newton): Cov = s^2 (J^T J)^-1 at the optimum, with
    # s^2 = RSS / (N - p) over all residuals (data, weighted depths and priors)
    rvec = residuals(sol.value, None)
    J = jax.jacfwd(lambda xf: residuals(xf, None))(sol.value)
    dof = max(int(rvec.size) - len(free), 1)
    s2 = float(jnp.sum(rvec ** 2)) / dof
    cov = s2 * jnp.linalg.pinv(J.T @ J)
    se = jnp.sqrt(jnp.clip(jnp.diag(cov), 0.0))
    corr = cov / jnp.outer(se, se)
    summary["uncertainty"] = {"free": free, "se": {n: float(v) for n, v in zip(free, se)}, "dof": dof, "s2": s2,
                              "corr": np.asarray(corr).round(3).tolist()}
    print("   standard errors: " + ", ".join(f"{n}={float(v):.3g}" for n, v in zip(free, se)), flush=True)

    def predicted(xf, E):
        xx = x0.at[idx].set(xf)
        Qr, parts = reduced_Q(xx, E, jnp.asarray([1e4]))
        dep = parts["Q_I"][0] / (3 * FARADAY * C_CR0) * 1e4 + parts["h_um"][0]
        return jnp.array([jnp.log10(jnp.maximum(Qr[0], 1e-6)), jnp.log10(dep)])

    for E in (1.75, 1.90, 2.10):
        ts, Q = data[E]
        Qr, parts = reduced_Q(x, E, jnp.asarray(ts))
        k = int(np.argmin(np.abs(depth["E_V_vs_KK"] - E)))
        kind = "predict" if E in POTENTIALS["predict"] else "fit"
        rms = float(np.sqrt(np.mean((np.log10(np.maximum(np.asarray(Qr), 1e-6)) - np.log10(Q)) ** 2)))
        row = {"kind": kind, "rms_logQ_reduced": rms, "Q10ks_reduced": float(Qr[-1]), "Q10ks_data": float(Q[-1]),
               "Q_I": float(parts["Q_I"][-1]), "Q_front": float(parts["Q_front"][-1]), "Q_Ni": float(parts["Q_Ni"][-1]),
               "front_depth_um": float(parts["h_um"][-1]),
               "Q_cath": float(jnp.asarray(parts["Q_cath"])[-1]),
               "Cr_depth_um": float(parts["Q_I"][-1] / (3 * FARADAY * C_CR0) * 1e4 + parts["h_um"][-1]),
               "w_layer_um_data": float(depth["w_layer_um"][k]),
               "h_dissolved_um_data": float(depth["h_dissolved_um"][k])}
        Jg = jax.jacfwd(lambda xf: predicted(xf, E))(sol.value)
        sd = np.sqrt(np.clip(np.diag(np.asarray(Jg @ cov @ Jg.T)), 0.0, None))
        row["log10_Q10ks_se"], row["log10_depth_se"] = float(sd[0]), float(sd[1])
        row["w_layer_sd_um_data"] = float(depth["w_layer_sd_um"][k])
        summary["potentials"][str(E)] = row
        print(f"   {E:+.2f} V ({kind}): reduced RMS {rms:.3f} dec; Q(10 ks) {row['Q10ks_reduced']:.3g} vs {Q[-1]:.3g} "
              f"C/cm2 [Cr I {row['Q_I']:.2g}, front {row['Q_front']:.3g}, Ni {row['Q_Ni']:.3g}]; Cr depth "
              f"{row['Cr_depth_um']:.3g} um (x/÷{10 ** min(row['log10_depth_se'], 9):.2f}) vs dealloyed layer "
              f"{row['w_layer_um_data']} ± {row['w_layer_sd_um_data']} um; Q x/÷{10 ** min(row['log10_Q10ks_se'], 9):.2f}",
              flush=True)

    # 2. full-model verification for this closure (same parameters)
    if not a.no_full:
        lsv_tag = tag.replace("_niPure", "").replace("_area", "").split("_epzc")[0]
        lsv = lsv_override or json.load(open(ROOT / f"results/bvddft/chan2024/pure_cr_lsv/fit_{lsv_tag}_lumped3_concentration.json"))
        fp = ROOT / f"results/bvddft/chan2024/pure_cr_film/film_{lsv_tag}_lumped3_concentration.json"
        film_p = json.load(open(fp))["film"] if fp.exists() else {"log10_kp": -0.81, "log10_Df": -4.04}
        edl = None if a.closure == "none" else InnerEDL.from_table(
            load_table(a.closure, a.eps), TRACE_NAMES, E_pzc=1.8)
        xf = x.at[NAMES.index("E_pzc")].set(
            epzc_override if epzc_override is not None else lsv["params"].get("E_pzc", 1.8))
        cell = build(xf, lsv["params"], film_p, edl, a.closure)
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
        curves = {}                 # for the publication figure (make_figures.py, Fig 6)
        for ax, E in zip(axes, (1.75, 1.90, 2.10)):
            ts, Q = data[E]
            t0 = time.time()
            cellE = (build(xf, lsv["params"], film_p, edl, a.closure, Sv=area_Sv(E), E_hold=E)
                     if (NI_AREA or RS_TABLE is not None) else cell)
            Qm, res = charge(cellE, E, ts)
            Qr, _ = reduced_Q(x, E, jnp.asarray(ts))
            row = summary["potentials"][str(E)]
            row["rms_logQ_full"] = float(np.sqrt(np.mean((np.log10(np.maximum(np.asarray(Qm), 1e-12)) - np.log10(Q)) ** 2)))
            row["Q10ks_full"] = float(Qm[-1])
            row["full_vs_reduced_rel"] = float(abs(Qm[-1] - Qr[-1]) / Qr[-1])
            k = f"{E:.2f}".replace(".", "p")
            curves[f"t_{k}"], curves[f"Qdata_{k}"] = np.asarray(ts), np.asarray(Q)
            curves[f"Qfull_{k}"], curves[f"Qreduced_{k}"] = np.asarray(Qm), np.asarray(Qr)
            _, parts = reduced_Q(x, E, jnp.asarray([1e4]))
            curves[f"depth_um_{k}"] = np.asarray(parts["h_um"][0] + parts["Q_I"][0] / (3 * FARADAY * C_CR0) * 1e4)
            print(f"   full {tag} {E:+.2f} V: Q(10 ks) {float(Qm[-1]):.3g} (reduced {float(Qr[-1]):.3g}, data {Q[-1]:.3g}); "
                  f"RMS {row['rms_logQ_full']:.3f} dec ({time.time() - t0:.0f} s)", flush=True)
            ax.loglog(ts, Q, "k.", label="Chan 2024 Fig 12")
            ax.loglog(ts, np.asarray(Qm), "r-", label=f"full model ({tag})")
            ax.loglog(ts, np.asarray(Qr), "b--", lw=1, label="reduced model")
            ax.set_title(f"{E:+.2f} V ({row['kind']})"); ax.set_xlabel("t (s)"); ax.set_ylabel("Q (C/cm²)")
            ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(out / f"ni20cr_{tag}.png", dpi=130)
        np.savez(out / f"ni20cr_{tag}_curves.npz", **curves)
    with open(out / f"ni20cr_{tag}.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
