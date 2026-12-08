"""Publication figures for the JES FLiNaK paper (plan P4.2), built from saved results.

Fig 1 (experiment-to-model map) is a standalone TikZ figure: figures/fig1_map.tex.

Figures whose inputs do not exist yet are skipped with a message. Closures are
drawn in a fixed categorical order (validated palette: first five slots of the
dataviz reference palette; three slots sit below 3:1 contrast on white, so every
series also gets a distinct line style and a direct label).

  python examples/chan2024_ni20cr_flinak/make_figures.py            # all available
  python examples/chan2024_ni20cr_flinak/make_figures.py --figs 3 4
"""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

import matplotlib  # noqa: E402
import numpy as np  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RES = ROOT / "results/bvddft"
OUT = RES / "figures_jes"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
# fixed closure order -> categorical slots 1..5 (never re-assigned when a closure is missing)
CLOSURES = [("none", "none (plain BV)", "#2a78d6", "-"),
            ("pb", "PB", "#eb6834", "--"),
            ("fmt", "FMT only", "#1baf7a", "-."),
            ("ddft2", "cDFT, ε = 2", "#eda100", "-"),
            ("ddft5", "cDFT, ε = 5", "#e87ba4", ":")]
STYLE = {k: (lab, col, ls) for k, lab, col, ls in CLOSURES}

plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2.0,
                     "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False})


def table(closure, eps, plane=""):
    f = RES / "chan2024/inner" / f"frumkin_{closure}_eps{eps:g}{plane}.npz"
    return np.load(f) if f.exists() else None


def label_end(ax, x, y, text, color):
    ax.annotate(text, (x[-1], y[-1]), xytext=(3, 0), textcoords="offset points",
                fontsize=7, color=INK2, va="center")


def ctable(eps, clo="ddft"):
    f = RES / f"chan2024/inner/frumkin_{clo}_eps{eps}_complex.npz"
    return np.load(f, allow_pickle=True) if f.exists() else None


def fig3():
    """ln F(U) for the three trace ions, PB vs FMT vs DDFT (eps 2 and 5), contact plane."""
    fig, axes = plt.subplots(1, 4, figsize=(12.5, 3.2), sharey=True)
    for ax, ion in zip(axes, ("Cr2+", "Cr3+", "Ni2+", "CrF6(3-)")):
        if ion == "CrF6(3-)":
            for key, eps in (("ddft2", 2), ("ddft5", 5)):
                t = ctable(eps)
                if t is not None:
                    lab, col, ls = STYLE[key]
                    ax.plot(t["U"], np.log(t["F"][:, list(t["names"]).index(ion)]), ls, color=col, label=lab)
            ax.axhline(0, color=INK2, lw=0.6)
            ax.set_title("(d) [CrF₆]³⁻ (complex)", color=INK)
            ax.set_xlabel("U = E − E_pzc (V)")
            continue
        for key, (clo, eps) in {"pb": ("pb", 2), "fmt": ("fmt", 2), "ddft2": ("ddft", 2),
                                "ddft5": ("ddft", 5)}.items():
            t = table(clo, eps)
            if t is None:
                continue
            j = list(t["names"]).index(ion)
            lab, col, ls = STYLE[key]
            ax.plot(t["U"], np.log(t["F"][:, j]), ls, color=col, label=lab)
        ax.axhline(0, color=INK2, lw=0.6)
        ax.set_title("(" + "abc"[("Cr2+", "Cr3+", "Ni2+").index(ion)] + ") " + ion.replace("2+", "²⁺").replace("3+", "³⁺"), color=INK)
        ax.set_xlabel("U = E − E_pzc (V)")
    axes[0].set_ylabel("ln F  (reaction zone / outer)")
    axes[1].legend(fontsize=7, loc="upper center")
    fig.tight_layout()
    return fig


def fig4():
    """Reaction-plane potential phi_rp(U) of Cr3+: inversion; contact vs first-shell plane."""
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.2), sharey=True)
    for ax, plane, title in zip(axes, ("", "_outer", "complex"), ("contact plane", "first-shell plane", "contact plane")):
        if plane == "complex":
            for key, eps in (("ddft2", 2), ("ddft5", 5)):
                t = ctable(eps)
                if t is not None:
                    lab, col, ls = STYLE[key]
                    ax.plot(t["U"], t["phi_rp"][:, list(t["names"]).index("CrF6(3-)")], ls, color=col, label=lab)
            ax.plot([-1.5, 1.5], [-1.5, 1.5], color=INK2, lw=0.8, ls=(0, (1, 2)))
            ax.set_title("(c) [CrF₆]³⁻ (complex), contact plane", color=INK)
            ax.set_xlabel("U = E − E_pzc (V)")
            continue
        for key, (clo, eps) in {"pb": ("pb", 2), "ddft2": ("ddft", 2), "ddft5": ("ddft", 5)}.items():
            t = table(clo, eps, plane)
            if t is None or "phi_rp" not in t:
                continue
            j = list(t["names"]).index("Cr3+")
            lab, col, ls = STYLE[key]
            ax.plot(t["U"], t["phi_rp"][:, j], ls, color=col, label=lab)
        ax.plot([-1.5, 1.5], [-1.5, 1.5], color=INK2, lw=0.8, ls=(0, (1, 2)))
        ax.annotate("φ_rp = U", (1.0, 1.0), xytext=(-40, 4), textcoords="offset points",
                    fontsize=7, color=INK2)
        ax.set_title(f"({'ab'[plane == '_outer']}) Cr³⁺, {title}", color=INK)
        ax.set_xlabel("U = E − E_pzc (V)")
    axes[0].set_ylabel("reaction-plane potential φ_rp (V)")
    axes[0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    return fig


def fig5():
    """Pure-Cr 1 mV/s LSV: data and each closure's fit (re-simulated from saved parameters)."""
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    import fit_pure_cr_lsv as L
    from ionax.bvddft.cell1d import Sweep
    from ionax.bvddft.electrode import InnerEDL
    E_d, i_d, _ = L.load_data()
    # (a) curves, (b) residuals at the data points (three-referee revision: open data markers, residual panel)
    fig, (ax, axr) = plt.subplots(1, 2, figsize=(8.4, 4.2), gridspec_kw={"width_ratios": [1.25, 1]})
    ax.semilogx(np.abs(i_d), E_d, "o", ms=3.2, mfc="none", mec=INK2, mew=0.7, label="Chan 2023, Fig. 4a")
    t_d = jnp.asarray((E_d - L.E_START) / L.RATE)
    lsvdir = RES / "chan2024/pure_cr_lsv"
    rv = RES / "chan2024/revision3/pure_cr"
    # consistent (frumkin) rate law, three-referee revision: (key, closure, eps, json, poorer, complex)
    best = [("none", "none", None, rv / "fit_none_lumped3_concentration_unc.json", False, False),
            ("pb", "pb", 2, rv / "fit_pb_eps2_contact_lumped3_frumkin.json", False, False),
            ("fmt", "fmt", 2, rv / "fit_fmt_eps2_contact_lumped3_frumkin.json", False, False),
            ("ddft5", "ddft", 5, rv / "fit_ddft_eps5_contact_lumped3_frumkin.json", False, False),
            ("cx5", "ddft", 5, rv / "fit_ddft_eps5_contact_complex_lumped3_frumkin_ligand.json", False, True)]
    for key, pat, cplx in (("ddft2", "fit_ddft_eps2_contact_lumped3_frumkin_ms*.json", False),
                           ("cx2", "fit_ddft_eps2_contact_complex_lumped3_frumkin_ligand_ms*.json", True)):
        ms = sorted(rv.glob(pat), key=lambda f: json.load(open(f))["rms_decades"])
        if ms and json.load(open(ms[0]))["rms_decades"] < 0.05:
            best.append((key, "ddft", 2, ms[0], False, cplx))
    curves = best + [("none", "none", None, lsvdir / "fit_none_lumped3_concentration.json", True, False)]
    t_end = (L.E_PEAK - L.E_START) / L.RATE
    inv = lambda al: (np.log((al - 0.05) / 0.9 / (1 - (al - 0.05) / 0.9)) + 2) / 4
    style = dict(STYLE); style["cx5"] = ("cDFT ε = 5, complexes", "#7d3c98", (0, (3, 1, 1, 1)))
    style["cx2"] = ("cDFT ε = 2, complexes", "#b03a2e", (0, (1, 1)))
    for key, clo, eps, f, poorer, cplx in curves:
        if not f.exists():
            continue
        j = json.load(open(f)); p = j["params"]
        x = np.array(L.X0, float)
        for k in ("log10_k1", "E0_1", "log10_ic0", "E_c"):
            x[L.NAMES.index(k)] = p[k]
        x[L.NAMES.index("log10_ilim")] = p.get("log10_ilim", 0.0)
        x[L.NAMES.index("alpha1")] = inv(p["alpha1"])
        x[L.NAMES.index("b_c")] = np.log(np.expm1(p["b_c"] - 0.01))
        epz = p.get("E_pzc", (j.get("branchwise") or {}).get("E_pzc_fixed"))
        if epz is not None:
            x[L.NAMES.index("E_pzc")] = epz
        L.TRACE_NAMES, L.TABLE_TAG = (("CrF4(2-)", "CrF6(3-)"), "_complex") if cplx else (("Cr2+", "Cr3+"), "")
        L.Z_TRACE = (-2.0, -3.0) if cplx else (2.0, 3.0)
        L.TS_EXCESS = True
        form = j.get("form", "concentration")
        edl = None if clo == "none" else InnerEDL.from_table(L.load_table(clo, eps), L.TRACE_NAMES, 0.9)
        cell = L.build(jnp.asarray(x), edl, clo, "lumped3", form)
        res = cell.simulate(Sweep(jnp.asarray(L.E_START), jnp.asarray(L.RATE)), t_end,
                            jnp.linspace(0, t_end, 400), rtol=1e-5, atol=1e-8)
        lab, col, ls = style[key]
        if poorer:
            ax.semilogx(np.abs(np.asarray(res.i)), np.asarray(res.E_app), "--", color=INK2, lw=1.2,
                        label="plain BV, poorer optimum (α≈0.07)")
        else:
            ax.semilogx(np.abs(np.asarray(res.i)), np.asarray(res.E_app), linestyle=ls, color=col, lw=1.6, label=lab)
            rd = cell.simulate(Sweep(jnp.asarray(L.E_START), jnp.asarray(L.RATE)), t_end, t_d,
                               rtol=1e-5, atol=1e-8)
            r = np.log10(np.maximum(np.abs(np.asarray(rd.i)), 1e-12)) - np.log10(np.abs(i_d))
            axr.plot(E_d, r, linestyle=ls, color=col, lw=1.2)
    ax.set_xlabel("|i| (A cm⁻²)"); ax.set_ylabel("E (V vs K⁺/K)")
    ax.set_xlim(1e-4, 1); ax.legend(fontsize=7.5, loc="lower left")
    ax.set_title("(a) 1 mV s⁻¹ polarization curve", color=INK, fontsize=10)
    axr.axhline(0, color=GRID if "GRID" in globals() else "#d9d8d3", lw=1.0, zorder=0)
    axr.axhspan(-0.03, 0.03, color="#e6e5df", zorder=-1, lw=0)
    axr.set_xlabel("E (V vs K⁺/K)"); axr.set_ylabel("log₁₀|i_model| − log₁₀|i_data|")
    axr.set_title("(b) residuals (band: digitization error)", color=INK, fontsize=10)
    for a_ in (ax, axr):
        a_.tick_params(labelsize=9)
        a_.xaxis.label.set_size(10); a_.yaxis.label.set_size(10)
    fig.tight_layout()
    return fig


def fig2():
    f = RES / "p23_jax_cd/curves.npz"
    if not f.exists():
        return None
    z = np.load(f)
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.3))
    axes[0].plot(z["rpm_sigma"], z["rpm_cd"], "-", color="#2a78d6", label="this work (cDFT)")
    axes[0].axhline(0.845, color="#eb6834", ls="--", lw=1.2, label="Frischknecht 2014 DFT at pzc")
    axes[0].axhline(0.71, color=INK2, ls=":", lw=1.2, label="Monte Carlo at pzc")
    axes[0].set_xlim(-0.3, 0.3); axes[0].set_xlabel("σ (C m⁻²)"); axes[0].set_ylabel("C_d (F m⁻²)")
    axes[0].set_title("(a) RPM, 1400 K, ε = 10", color=INK); axes[0].legend(fontsize=7)
    for (eps, col, ls) in ((10, "#2a78d6", "-"), (5, "#eb6834", "--"), (2, "#1baf7a", "-.")):
        axes[1].plot(z["licl_phi"], z[f"licl_cd_eps{eps}"], ls, color=col, label=f"ε = {eps}")
    axes[1].set_xlabel("φ₀ (V)"); axes[1].set_ylabel("C_d (F m⁻²)")
    axes[1].set_title("(b) LiCl, 1300 K", color=INK); axes[1].legend(fontsize=7)
    # (c) FLiNaK itself: C_d = d sigma / dU from the electrode charge of the Frumkin tables
    ax = axes[2]
    for key, (clo, eps) in {"pb": ("pb", 2), "fmt": ("fmt", 2), "ddft2": ("ddft", 2), "ddft5": ("ddft", 5)}.items():
        t = table(clo, eps)
        if t is None:
            continue
        U, sg = np.asarray(t["U"]), np.asarray(t["sigma"])
        lab, col, ls = STYLE[key]
        ax.plot(U, np.gradient(sg, U), ls, color=col, label=lab)
        if clo == "ddft":
            u0 = float(np.interp(0.0, sg, U))            # sigma = 0
            ax.plot([u0, u0], [0, 0.07], "-", color=col, lw=1.4)
    ax.set_xlabel("U = φ(0) − φ_bulk (V)"); ax.set_ylabel("C_d = dσ/dU (F m⁻²)")
    ax.set_title("(c) FLiNaK, 600 °C", color=INK); ax.legend(fontsize=7)
    fig.tight_layout()
    return fig


NI_TAGS = {"none": "none"}
# three-referee revision: refits with the consistent (Frumkin-Butler-Volmer) rate law, full model
# (results/bvddft/chan2024/revision3/ni20cr_full); the no-double-layer run does not depend on the rate-law form
NI_DIR = {}
NI_EXTRA = {"pb2r": ("pb_eps2_contact_epzc0.85_edlfit_frumkin", "PB ε = 2, refit", "#8e44ad", (0, (5, 1))),
            "ddft5r": ("ddft_eps5_contact_epzc0.85_edlfit_frumkin", "cDFT ε = 5, bare, refit", "#c98a00", (0, (1, 1)))}
for _k, (_t, _lab, _col, _ls) in NI_EXTRA.items():
    NI_TAGS[_k] = _t
    NI_DIR[_k] = "chan2024/revision3/ni20cr_full"
    STYLE[_k] = (_lab, _col, _ls)


def fig6():
    """Ni20Cr: Q(t) fit (+1.75/+2.10 V) and blind (+1.90 V) per closure, blind LSV, depths."""
    ni = RES / "chan2024/ni20cr"
    nid = {k: RES / NI_DIR[k] if k in NI_DIR else ni for k in NI_TAGS}
    runs = {k: np.load(nid[k] / f"ni20cr_{t}_curves.npz") for k, t in NI_TAGS.items()
            if (nid[k] / f"ni20cr_{t}_curves.npz").exists()}
    if not runs:
        return None
    fig = plt.figure(figsize=(10, 6.4))
    gs = fig.add_gridspec(2, 3)
    first = next(iter(runs.values()))
    for col, (E, kind) in enumerate(((1.75, "fit"), (1.90, "blind"), (2.10, "fit"))):
        ax = fig.add_subplot(gs[0, col])
        k = f"{E:.2f}".replace(".", "p")
        ax.loglog(first[f"t_{k}"], first[f"Qdata_{k}"], "o", ms=2.5, color=INK2, label="Chan 2024")
        for key, z in runs.items():
            Q = z[f"Qfull_{k}"]
            if np.all(np.isfinite(Q)):
                lab, colr, ls = STYLE[key]
                ax.loglog(z[f"t_{k}"], Q, linestyle=ls, color=colr, lw=1.6, label=lab)
        ax.set_title(f"({'abc'[col]}) {E:+.2f} V ({kind})", color=INK); ax.set_xlabel("t (s)")
        if col == 0:
            ax.set_ylabel("Q (C cm⁻²)"); ax.legend(fontsize=5.5, loc="upper left")
    ax = fig.add_subplot(gs[1, :2])
    pol = RES / "chan2024/polarization"
    shown_data = False
    for eps in (2, 5):
        f = pol / f"ni20cr_lsv_eps{eps}_curves.npz"
        if not f.exists():
            continue
        z = np.load(f)
        if not shown_data:
            ax.semilogx(z["i_data"], z["E_data"], "o", ms=2, color=INK2, label="Chan 2024 Fig 1b")
            shown_data = True
        for key, t in NI_TAGS.items():
            if f"i_{t}" in z.files and (eps == 5) == key.endswith("5"):
                lab, colr, ls = STYLE[key]
                Em, im = z[f"E_{t}"], z[f"i_{t}"]
                keep = Em > 1.61              # drop the start-of-sweep transient at t ~ 0
                ax.semilogx(im[keep], Em[keep], ls, color=colr, lw=1.6, label=f"{lab} (blind)")
    ax.set_xscale("log")
    ax.set_xlabel("|i| (A cm⁻²)"); ax.set_ylabel("E (V vs K⁺/K)"); ax.set_ylim(1.6, 2.6)
    ax.set_xlim(1e-4, 2)
    ax.set_title("(d) 1 mV s⁻¹ polarization curve", color=INK)
    if shown_data:
        ax.legend(fontsize=6.5, loc="upper left")
    ax = fig.add_subplot(gs[1, 2])
    import fit_ni20cr as N
    d = N.read_csv("table2_depth_ligament.csv")
    Es = np.array([1.75, 1.90, 2.10])
    meas = [float(d["w_layer_um"][int(np.argmin(np.abs(d["E_V_vs_KK"] - E)))]) for E in Es]
    meas_sd = [float(d["w_layer_sd_um"][int(np.argmin(np.abs(d["E_V_vs_KK"] - E)))]) for E in Es]
    model = [float(first[f"depth_um_{E:.2f}".replace(".", "p", 1)]) for E in Es]
    w = 0.035
    ax.bar(Es - w / 2, meas, w, color=INK2, yerr=meas_sd, capsize=2, ecolor=INK,
           label="measured ± spread (Table II)")
    ax.bar(Es + w / 2, model, w, color=STYLE["none"][1], label="model (front + Stage I)")
    ax.set_title("(e) dealloyed depth", color=INK)
    ax.set_xticks(Es); ax.set_xticklabels([f"{E:+.2f}" for E in Es]); ax.set_xlabel("E (V)")
    ax.set_ylabel("dealloyed depth at 10 ks (µm)"); ax.set_ylim(0, 1.3 * max([m + e for m, e in zip(meas, meas_sd)] + model))
    ax.legend(fontsize=6.5, loc="upper left")
    fig.tight_layout()
    return fig


def fig7():
    """Bicrystal at +1.75 V, boundary refined at fixed capacity D_GB x width (second referee report).

    Uses bicrystal_width_convergence_curves.npz (bicrystal_width_convergence.py); falls back to the
    wide-cell runs of bicrystal_3d.py when it does not exist yet."""
    f = RES / "chan2024/bicrystal/bicrystal_width_convergence_curves.npz"
    if not f.exists():
        return fig7_wide()
    z = np.load(f)
    nxs = [n for n in (40, 80, 160, 320) if f"theta_{n}" in z.files]
    blues = dict(zip((40, 80, 160, 320), ["#9ecae1", "#4292c6", "#2171b5", "#08306b"]))   # coarse -> fine
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for n in nxs:
        lab = f"{float(z[f'dx_nm_{n}']):g} nm"
        axes[0].semilogy(z[f"x_um_{n}"], np.maximum(z[f"theta_{n}"], 1e-12), color=blues[n], label=lab)
        axes[1].semilogx(np.maximum(z["y_um"], 1e-4), z[f"c_gb_{n}"], color=blues[n])
    n_ref = nxs[-1]
    axes[1].semilogx(np.maximum(z["y_um"], 1e-4), z[f"c_grain_{n_ref}"], color=INK2, ls="--", label="grain")
    axes[0].set_xlabel("x (µm)"); axes[0].set_ylabel("surface Cr activity θ (10 ks)")
    axes[0].legend(title="boundary cell", fontsize=6.5, title_fontsize=7)
    axes[1].set_xlabel("depth (µm)"); axes[1].set_ylabel("c_Cr / c₀ along the boundary")
    axes[1].set_xlim(1e-3, 30); axes[1].legend(fontsize=6.5, loc="lower right")
    y = z["y_um"]
    n = int(np.searchsorted(y, 3.0))
    x = z[f"x_um_{n_ref}"]
    im = axes[2].pcolormesh(x, y[:n], z[f"c_field_{n_ref}"][:, :n].T, cmap="Blues_r", vmin=0, vmax=1,
                            shading="nearest")
    axes[2].set_xlim(1.6, 2.4); axes[2].set_ylim(y[n - 1], 0); axes[2].grid(False)
    fig.colorbar(im, ax=axes[2], label="c_Cr / c₀")
    axes[2].set_xlabel("x (µm)"); axes[2].set_ylabel("depth (µm)")
    axes[2].set_title(f"{float(z[f'dx_nm_{n_ref}']):g} nm cell", color=INK)
    fig.tight_layout()
    return fig


def fig7_wide():
    """Bicrystal at +1.75 V: surface activity across the boundary, depth profiles, depletion map."""
    f = RES / "chan2024/bicrystal/bicrystal_1p75V_curves.npz"
    if not f.exists():
        return None
    z = np.load(f)
    ratios = ["1", "100", "1000", "10000"]
    blues = ["#9ecae1", "#4292c6", "#2171b5", "#08306b"]       # sequential: magnitude of D_GB/D_lat
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for r, c in zip(ratios, blues):
        axes[0].semilogy(z["x_um"], np.maximum(z[f"theta_{r}"], 1e-12), color=c, label=f"{float(r):g}")
        axes[1].semilogx(np.maximum(z["y_um"], 1e-4), z[f"c_gb_{r}"], color=c)
    axes[1].semilogx(np.maximum(z["y_um"], 1e-4), z["c_grain_10000"], color=INK2, ls="--", label="grain")
    axes[0].set_xlabel("x (µm)"); axes[0].set_ylabel("surface Cr activity θ (10 ks)")
    axes[0].legend(title="D_GB/D_lat", fontsize=6.5, title_fontsize=7)
    axes[1].set_xlabel("depth (µm)"); axes[1].set_ylabel("c_Cr / c₀ along the boundary")
    axes[1].set_xlim(1e-3, 30); axes[1].legend(fontsize=6.5, loc="lower right")
    y = z["y_um"]
    n = int(np.searchsorted(y, 8.0))
    # pcolormesh on the real (geometric) node depths; imshow would space the rows evenly
    im = axes[2].pcolormesh(z["x_um"], y[:n], z["c_field_1e4"][:, :n].T, cmap="Blues_r",
                            vmin=0, vmax=1, shading="nearest")
    axes[2].set_ylim(y[n - 1], 0); axes[2].grid(False)
    fig.colorbar(im, ax=axes[2], label="c_Cr / c₀")
    axes[2].set_xlabel("x (µm)"); axes[2].set_ylabel("depth (µm)")
    axes[2].set_title("D_GB/D_lat = 10⁴", color=INK)
    fig.tight_layout()
    return fig


FIGS = {2: fig2, 3: fig3, 4: fig4, 5: fig5, 6: fig6, 7: fig7}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--figs", nargs="+", type=int, default=sorted(FIGS))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for k in a.figs:
        fig = FIGS[k]()
        if fig is None:
            print(f"Fig {k}: inputs not available yet; skipped")
            continue
        for ext in ("pdf", "png"):
            fig.savefig(OUT / f"fig{k}.{ext}", dpi=300 if ext == "png" else None)
        plt.close(fig)
        print(f"Fig {k} -> {OUT}/fig{k}.pdf")


if __name__ == "__main__":
    main()
