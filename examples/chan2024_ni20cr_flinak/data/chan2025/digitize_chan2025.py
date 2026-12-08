"""Digitise Chan et al., npj Mater. Degrad. 9, 135 (2025) into CSVs.

Cold-worked Ni-20Cr (wt%) in molten FLiNaK at 600 C, potentiostatic holds at
+1.75 and +1.90 V vs K+/K (Chan's pseudo-K+/K convention).

Reproduces every CSV in this folder from the local (copyrighted, untracked)
sources under MoltenFLiNaKSalt/papers/chan2025_coldwork/:

* Figure 4.jpg / Figure 7.jpg (the embedded 300 ppi rasters of the PDF):
  i_electric(t) panels (a)-(c) for 10/30/50 % CW at +1.75 V (Fig. 4) and
  +1.90 V (Fig. 7). The paper shows no 0 % CW transient.
* Tables 1-5, transcribed by hand from paper.pdf (values typed below, checked
  against a 300 dpi render of the PDF).

Method for the i(t) panels (pixel based, no eyeballing):
1. Panels are located from the long black vertical spines; the bottom spine
   row is the longest black row to the right of each spine.
2. x axis: all 5 major (decade) and 32 minor tick marks below the bottom spine
   are detected by tick length; log10(t) is fitted linearly to column.
3. y axis: the 7 outward major ticks (1e-1 ... 1e-7 A/cm^2) plus the centre of
   the bottom spine (1e-8) are fitted linearly (log10 i vs row).
4. The curve is isolated by a colour mask (red / blue / green) inside the
   frame. For every pixel column the rows of the mask give the top, bottom and
   median row. Columns are grouped into 200 log-spaced time bins; per bin we
   report the median-row current (i_center) and the extreme rows corrected by
   half the line thickness (i_upper, i_lower). In smooth segments the three
   agree; in the noisy segments (dense vertical strokes) upper/lower are the
   envelope of the plotted oscillation and i_center is only the pixel median.
5. Q(t) = cumulative trapezoid integral of each column from the first bin
   (t ~ 1 s), given as a derived convenience.

Outputs go next to this script; overlays go to ./check/ (gitignored).
Run:  python examples/chan2024_ni20cr_flinak/data/chan2025/digitize_chan2025.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[4]
SRC = ROOT / "MoltenFLiNaKSalt" / "papers" / "chan2025_coldwork"
SRC_REL = SRC.relative_to(ROOT)
OUT = Path(__file__).resolve().parent
CHECK = OUT / "check"

CITE = ("Chan et al., npj Materials Degradation 9, 135 (2025), "
        "doi:10.1038/s41529-025-00678-4")
COMMON = [
    f"source_paper: {CITE}",
    "system: Ni-20Cr (wt%) cold-worked (CW = % cross-section reduction by rolling), "
    "molten FLiNaK (46.5-11.5-42 mol%, unpurified), T = 600 C",
    "potential_convention: V vs K+/K, Chan/Scully dynamic reference (Pt CV every 1 ks); "
    "drift <= +-50 mV over 10 ks (paper Fig. S2)",
]


# ----------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------
def runs(mask1d: np.ndarray, gap: int = 1) -> list[tuple[int, int]]:
    """Return (start, end) index pairs of True runs, merging gaps <= gap."""
    idx = np.flatnonzero(mask1d)
    if idx.size == 0:
        return []
    out, s, p = [], idx[0], idx[0]
    for i in idx[1:]:
        if i <= p + gap:
            p = i
        else:
            out.append((int(s), int(p)))
            s = p = i
    out.append((int(s), int(p)))
    return out


def write_csv(path: Path, header: list[str], columns: list[str], rows: list[list]) -> None:
    with open(path, "w") as f:
        for h in header:
            f.write(f"# {h}\n")
        f.write(",".join(columns) + "\n")
        for r in rows:
            f.write(",".join(_fmt(v) for v in r) + "\n")
    print(f"wrote {path.relative_to(ROOT)}  ({len(rows)} rows)")


def _fmt(v) -> str:
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if not np.isfinite(v):
        return ""
    return f"{v:.5g}"


# ----------------------------------------------------------------------------
# axis calibration
# ----------------------------------------------------------------------------
def load(fig: int) -> np.ndarray:
    return np.asarray(Image.open(SRC / "figures" / f"Figure {fig}.jpg").convert("RGB")).astype(int)


def find_top_panels(img: np.ndarray) -> list[dict]:
    """Locate the three i(t) panels in the top half of Fig. 4 / Fig. 7."""
    blk = img.max(2) < 120
    H, W = blk.shape
    top = blk[: H // 2]
    spines = runs(top.sum(0) > 200, gap=3)
    panels = []
    for k, (c0, c1) in enumerate(spines):
        xend = spines[k + 1][0] - 20 if k + 1 < len(spines) else W
        seg = top[:, c1 + 1: xend]
        r0, r1 = runs(seg.sum(1) > 300)[-1]
        panels.append(dict(c0=c0, c1=c1, r0=r0, r1=r1, xend=xend))
    return panels


def calibrate(img: np.ndarray, p: dict, y_decades=(-1, -8)) -> dict:
    """Fit pixel -> log10 for both axes of one log-log panel."""
    blk = img.max(2) < 120
    c0, c1, r0, r1, xend = p["c0"], p["c1"], p["r0"], p["r1"], p["xend"]
    # --- x ticks below bottom spine: length of black run downward
    L = np.zeros(img.shape[1], int)
    for c in range(c0, xend):
        n = 0
        for v in blk[r1 + 1: r1 + 25, c]:
            if not v:
                break
            n += 1
        L[c] = n
    ticks = [((s + e) / 2.0, L[s: e + 1].max()) for s, e in runs(L >= 2)]
    lmax = max(t[1] for t in ticks)
    major = [t[0] for t in ticks if t[1] >= lmax - 2]
    minor = [t[0] for t in ticks if t[1] < lmax - 2]
    assert len(major) == 5, f"expected 5 major x ticks, got {major}"
    xs, xv = [], []
    for d, m in enumerate(major):  # decades 10^0 .. 10^4
        xs.append(m)
        xv.append(float(d))
    for m in minor:
        d = int(np.searchsorted(major, m)) - 1
        # minor ticks at 2..9 inside decade d: choose nearest log position
        frac = (m - major[d]) / (major[d + 1] - major[d])
        k = np.argmin(np.abs(np.log10(np.arange(2, 10)) - frac)) + 2
        xs.append(m)
        xv.append(d + np.log10(k))
    bx = np.polyfit(xs, xv, 1)
    rx = np.array(xv) - np.polyval(bx, xs)
    # --- y ticks: outward black marks in 6 columns left of the spine
    band = blk[:r0, c0 - 6: c0]
    yt = [(s + e) / 2.0 for s, e in runs(band.sum(1) >= 3)]
    yt = [y for y in yt if y < r0 - 10]
    assert len(yt) == 7, f"expected 7 y ticks, got {yt}"
    ys = yt + [(r0 + r1) / 2.0]
    yv = list(np.arange(y_decades[0], y_decades[0] - 7, -1)) + [y_decades[1]]
    by = np.polyfit(ys, yv, 1)
    ry = np.array(yv) - np.polyval(by, ys)
    return dict(bx=bx, by=by, xticks=list(zip(xs, xv)), yticks=list(zip(ys, yv)),
                rms_x=float(np.sqrt(np.mean(rx ** 2))), rms_y=float(np.sqrt(np.mean(ry ** 2))),
                x_major=major)


def colour_mask(img: np.ndarray, name: str) -> np.ndarray:
    R, G, B = img[..., 0], img[..., 1], img[..., 2]
    if name == "red":
        return (R > 150) & (R - G > 80) & (R - B > 80)
    if name == "blue":
        return (B > 110) & (B - R > 50) & (B - G > 15)
    if name == "green":
        return (G > 100) & (G - R > 40) & (G - B > 40)
    raise ValueError(name)


# ----------------------------------------------------------------------------
# curve extraction
# ----------------------------------------------------------------------------
def trace_it(img: np.ndarray, p: dict, cal: dict, colour: str, nbin: int = 200) -> dict:
    mask = colour_mask(img, colour)
    c1, r0 = p["c1"], p["r0"]
    cmax = int(round(cal["x_major"][-1])) + 4
    sub = mask[: r0, c1 + 1: cmax]
    cols = np.arange(c1 + 1, cmax)
    top = np.full(cols.size, np.nan)
    bot = np.full(cols.size, np.nan)
    med = np.full(cols.size, np.nan)
    for j in range(cols.size):
        r = np.flatnonzero(sub[:, j])
        if r.size:
            top[j], bot[j], med[j] = r.min(), r.max(), np.median(r)
    ok = np.isfinite(med)
    # line thickness: median vertical extent in columns whose extent is small
    ext = (bot - top + 1)[ok]
    thick = float(np.median(ext[ext <= np.percentile(ext, 40)]))
    half = (thick - 1) / 2.0
    logt = np.polyval(cal["bx"], cols)
    lt_ok = logt[ok]
    edges = np.linspace(lt_ok.min(), lt_ok.max() + 1e-9, nbin + 1)
    out = {k: [] for k in ("t", "i_c", "i_u", "i_l", "n")}
    rows_all = {j: np.flatnonzero(sub[:, j]) for j in np.flatnonzero(ok)}
    for b in range(nbin):
        sel = np.flatnonzero(ok & (logt >= edges[b]) & (logt < edges[b + 1]))
        if sel.size == 0:
            continue
        rr = np.concatenate([rows_all[j] for j in sel])
        rc = float(np.median(rr))
        ru = min(float(rr.min()) + half, rc)
        rl = max(float(rr.max()) - half, rc)
        out["t"].append(10 ** float(np.mean(logt[sel])))
        out["i_c"].append(10 ** float(np.polyval(cal["by"], rc)))
        out["i_u"].append(10 ** float(np.polyval(cal["by"], ru)))
        out["i_l"].append(10 ** float(np.polyval(cal["by"], rl)))
        out["n"].append(int(sel.size))
    res = {k: np.array(v) for k, v in out.items()}
    res["thick_px"] = thick
    res["px"] = dict(cols=cols, top=top, bot=bot, med=med)
    return res


def cumQ(t: np.ndarray, i: np.ndarray) -> np.ndarray:
    return np.concatenate([[0.0], np.cumsum(0.5 * (i[1:] + i[:-1]) * np.diff(t))])


def overlay(img: np.ndarray, p: dict, cal: dict, tr: dict, fname: str, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x0, x1 = p["c0"] - 60, min(int(cal["x_major"][-1]) + 30, img.shape[1])
    y0, y1 = 0, p["r1"] + 40
    crop = img[y0:y1, x0:x1].astype(np.uint8)
    fig, ax = plt.subplots(figsize=(12, 8), dpi=110)
    ax.imshow(crop, extent=(x0, x1, y1, y0), alpha=0.55)
    bx, by = cal["bx"], cal["by"]
    cx = (np.log10(tr["t"]) - bx[1]) / bx[0]
    for key, st in (("i_c", "k."), ("i_u", "m-"), ("i_l", "c-")):
        ry = (np.log10(tr[key]) - by[1]) / by[0]
        ax.plot(cx, ry, st, ms=2.5, lw=0.8, label=key)
    for xs, _ in cal["xticks"]:
        ax.axvline(xs, color="orange", lw=0.4, ymin=0, ymax=0.04)
    for ys, _ in cal["yticks"]:
        ax.plot([p["c0"] - 12, p["c0"]], [ys, ys], color="orange", lw=1.2)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.set_title(f"{title}\nrms tick residual x={cal['rms_x']:.4f} dec, y={cal['rms_y']:.4f} dec; "
                 f"line thickness {tr['thick_px']:.0f} px", fontsize=9)
    ax.legend(fontsize=8, loc="lower left")
    CHECK.mkdir(exist_ok=True)
    fig.savefig(CHECK / fname, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------
# figure panels
# ----------------------------------------------------------------------------
PANELS = [
    # fig, panel index, label, CW, potential, colour
    (4, 0, "a", 10, 1.75, "red"),
    (4, 1, "b", 30, 1.75, "blue"),
    (4, 2, "c", 50, 1.75, "green"),
    (7, 0, "a", 10, 1.90, "red"),
    (7, 1, "b", 30, 1.90, "blue"),
    (7, 2, "c", 50, 1.90, "green"),
]


def do_transients() -> list[dict]:
    summary = []
    cache = {}
    for fig, k, lab, cw, E, colour in PANELS:
        if fig not in cache:
            img = load(fig)
            cache[fig] = (img, find_top_panels(img))
        img, panels = cache[fig]
        p = panels[k]
        cal = calibrate(img, p)
        tr = trace_it(img, p, cal, colour)
        t = tr["t"]
        Qc, Qu, Ql = cumQ(t, tr["i_c"]), cumQ(t, tr["i_u"]), cumQ(t, tr["i_l"])
        # noise flag: envelope wider than 0.15 decade
        spread = np.log10(tr["i_u"] / tr["i_l"])
        noisy = (spread > 0.15).astype(int)
        dpx_y = abs(1.0 / cal["by"][0])  # px per decade
        unc_c = 0.5 / dpx_y * 2 + cal["rms_y"]  # +-1 px on median + calibration
        stem = f"fig{fig}{lab}_it_{cw}CW_{E:.2f}V"
        hdr = COMMON + [
            f"figure: Fig. {fig}({lab}), i_electric vs time, {cw} % CW, E_applied = +{E:.2f} V vs K+/K, "
            f"10 ks potentiostatic hold (file {SRC_REL}/figures/Figure {fig}.jpg, "
            f"panel columns {p['c0']}-{int(cal['x_major'][-1])}, rows 0-{p['r1']})",
            "axes: x = time t [s], log10 axis 1e0..1e4; y = i_electric [A/cm^2], log10 axis 1e-8..1e-1",
            "calibration_x: log10(t) = a + b*col fitted to 5 major (decade) + 32 minor ticks: "
            f"b = {cal['bx'][0]:.6g} dec/px, a = {cal['bx'][1]:.6g}; rms residual {cal['rms_x']:.4f} dec; "
            f"major ticks at cols {', '.join(f'{m:.1f}' for m in cal['x_major'])} = 1e0..1e4 s",
            ("y tick labels are printed only on panel (a); panels (b),(c) carry the same 7 major ticks above the spine and are "
             "assumed to span the same 1e-8..1e-1 range" if lab != "a" else "y tick labels printed on this panel"),
            "calibration_y: log10(i) = a + b*row fitted to 7 outward major ticks (1e-1..1e-7) + bottom spine centre (1e-8): "
            f"b = {cal['by'][0]:.6g} dec/px, a = {cal['by'][1]:.6g}; rms residual {cal['rms_y']:.4f} dec; "
            "tick rows " + ", ".join(f"{y:.1f}={v:g}" for y, v in cal["yticks"]),
            f"method: colour mask '{colour}' inside the frame, per pixel column top/median/bottom row, "
            f"200 log-spaced time bins; line thickness {tr['thick_px']:.0f} px, envelopes corrected by half thickness",
            f"columns: t_s = bin-centre time [s]; i_center_A_cm2 = median-row current [A/cm^2]; "
            "i_upper_A_cm2 / i_lower_A_cm2 = upper / lower envelope of the drawn trace in the bin [A/cm^2]; "
            "noisy = 1 where the envelope spans > 0.15 decade (dense oscillating strokes); "
            "n_cols = pixel columns in the bin; Q_center/upper/lower_C_cm2 = derived cumulative "
            "trapezoid integral of the respective column from the first point [C/cm^2]",
            f"uncertainty: i_center in smooth segments about +-{unc_c:.3f} decade "
            f"(+-{(10**unc_c-1)*100:.0f} %; +-1 px median, calibration rms); time +-{0.5*abs(cal['bx'][0])+cal['rms_x']:.3f} decade. "
            "In noisy segments i_center is NOT a time average; use the envelopes as bounds. "
            "Current as plotted by the authors; the paper does not say whether the plotted i includes its impurity cathodic-current "
            "correction (Fig. S7/Table S3, SI not available); no iR correction is mentioned.",
            "notes: steps/spikes at 1 ks multiples are Pt-WE CV interruptions (paper Methods). "
            "Normalising area not stated in the paper. No 0 % CW transient is shown in the paper "
            "(Table 1 cites the 0 % CW value to Mills et al. 2025).",
        ]
        rows = [[t[j], tr["i_c"][j], tr["i_u"][j], tr["i_l"][j], int(noisy[j]), int(tr["n"][j]),
                 Qc[j], Qu[j], Ql[j]] for j in range(t.size)]
        write_csv(OUT / f"{stem}.csv", hdr,
                  ["t_s", "i_center_A_cm2", "i_upper_A_cm2", "i_lower_A_cm2", "noisy", "n_cols",
                   "Q_center_C_cm2", "Q_upper_C_cm2", "Q_lower_C_cm2"], rows)
        overlay(img, p, cal, tr, f"{stem}.png", f"Chan 2025 Fig. {fig}({lab}) {cw}% CW +{E:.2f} V")

        def at(tq, key="i_c"):
            return float(10 ** np.interp(np.log10(tq), np.log10(t), np.log10(tr[key])))

        def Qat(tq, arr):
            return float(np.interp(tq, t, arr))

        summary.append(dict(stem=stem, i1=at(t[0] * 1.0001), i10=at(10), i100=at(100), i1k=at(900),
                            i10k=at(t[-1]), Q1k=(Qat(1000, Qc), Qat(1000, Ql), Qat(1000, Qu)),
                            Q10k=(Qc[-1], Ql[-1], Qu[-1]), t0=t[0], t1=t[-1],
                            rms=(cal["rms_x"], cal["rms_y"])))
    return summary


# ----------------------------------------------------------------------------
# tables (transcribed from paper.pdf; checked against a 300 dpi render)
# ----------------------------------------------------------------------------
def do_tables() -> None:
    thdr = COMMON + [
        "method: typed by hand from the printed table in paper.pdf, checked against a 300 dpi render; "
        "values exactly as printed (+- values are the paper's standard deviations)",
    ]
    # Table 1 -------------------------------------------------------------
    write_csv(
        OUT / "table1_ielectric_190V.csv",
        thdr + [
            "table: Table 1 (paper p. 6), i_electric at +1.90 V vs K+/K in molten FLiNaK, 600 C",
            "columns: sample; i_electric_A_cm2 [A/cm^2]; ratio_to_pure_Ni [-] (i_electric / i_electric of pure Ni, as printed); "
            "cited_ref = superscript reference printed next to the value (34 = Mills et al. 2025, 58 = Chan et al. 2024); blank = this work",
            "notes: time window / averaging behind these values is not stated. The CW values agree with the digitised Fig. 7 "
            "current at the first point (t ~ 1 s): 1.42e-3, 4.11e-3, 3.24e-3 A/cm^2 for 10/30/50 % CW (fig7*_it_*.csv), so Table 1 "
            "appears to report the initial current, not a hold average. The 0 % CW value is taken from ref. 34 (Mills 2025), "
            "not from Chan 2024, and not measured in this paper.",
        ],
        ["sample", "i_electric_A_cm2", "ratio_to_pure_Ni", "cited_ref"],
        [["pure Ni", 1.19e-4, 1, "34"], ["pure Cr", 2.50e-2, 2.10e2, "58"],
         ["Ni20Cr 0% CW", 1.44e-3, 1.21e1, "34"], ["Ni20Cr 10% CW", 1.48e-3, 1.24e1, ""],
         ["Ni20Cr 30% CW", 4.15e-3, 3.49e1, ""], ["Ni20Cr 50% CW", 3.24e-3, 2.72e1, ""]],
    )
    # Table 2 -------------------------------------------------------------
    t2 = [  # CW, E, lpore, sd, lig, sd, h, sd
        (0, 1.75, 0.46, 0.15, 0.55, 0.06, 1.60, 0.25),
        (10, 1.75, 0.46, 0.06, 0.63, 0.15, 2.71, 0.61),
        (30, 1.75, 0.67, 0.18, 1.03, 0.35, 13.2, 1.95),
        (50, 1.75, 0.65, 0.07, 1.13, 0.45, 9.29, 1.16),
        (0, 1.90, 0.65, 0.20, 1.08, 0.20, 8.47, 2.36),
        (10, 1.90, 1.09, 0.29, 1.04, 0.21, 12.0, 3.04),
        (30, 1.90, 1.66, 0.61, 1.69, 0.39, 28.0, 4.97),
        (50, 1.90, 0.23, 0.22, 2.47, 0.30, 30.2, 3.90),
    ]
    write_csv(
        OUT / "table2_morphology_10ks.csv",
        thdr + [
            "table: Table 2 (paper p. 6), plan-view pore width and ligament width, cross-section dealloying depth, after 10 ks",
            "columns: cold_work_pct [%]; E_V_KK [V vs K+/K]; l_pore_um, l_pore_sd_um [um]; lambda_ligament_um, lambda_ligament_sd_um [um]; "
            "h_dissolved_um, h_dissolved_sd_um [um] (footnote a: 'the depth of Cr depletion measured in Figs. 3-6')",
            "notes: 0 % CW baseline differs from Chan et al. 2024 at +1.75 V (h 1.60 vs 0.81 um, lambda 0.55 vs 0.29 um); "
            "the paper cites its 0 % CW current to Mills et al. 2025. Treat replicate scatter as ~2x in depth.",
        ],
        ["cold_work_pct", "E_V_KK", "l_pore_um", "l_pore_sd_um", "lambda_ligament_um", "lambda_ligament_sd_um",
         "h_dissolved_um", "h_dissolved_sd_um"],
        [list(r) for r in t2],
    )
    # Table 3 -------------------------------------------------------------
    t3 = [(0.5, 0.39, 0.08, 0.66, 0.05, 3.77, 0.48), (1.0, 0.39, 0.19, 0.67, 0.27, 5.99, 0.85),
          (5.0, 0.49, 0.12, 1.19, 0.09, 25.3, 4.84), (10, 0.23, 0.23, 2.47, 0.30, 30.2, 3.90)]
    write_csv(
        OUT / "table3_depth_vs_time_50CW_190V.csv",
        thdr + [
            "table: Table 3 (paper p. 10), time series for 50 % CW Ni20Cr at +1.90 V vs K+/K, FLiNaK 600 C (cross sections in Fig. 8)",
            "columns: t_s [s] (paper gives ks: 0.5, 1.0, 5.0, 10); l_pore_um, l_pore_sd_um [um]; lambda_ligament_um, lambda_ligament_sd_um [um]; "
            "h_dealloyed_um, h_dealloyed_sd_um [um] (error bars = +- sd as printed)",
            "notes: the only measured depth-vs-time series in the Chan/Scully set. The paper does not say whether these are separate "
            "samples or one interrupted sample. The 10 ks row repeats Table 2 (50 % CW, +1.90 V).",
        ],
        ["t_s", "l_pore_um", "l_pore_sd_um", "lambda_ligament_um", "lambda_ligament_sd_um", "h_dealloyed_um", "h_dealloyed_sd_um"],
        [[r[0] * 1000.0] + list(r[1:]) for r in t3],
    )
    # Table 4 -------------------------------------------------------------
    write_csv(
        OUT / "table4_diffusivities.csv",
        thdr + [
            "table: Table 4 (paper p. 11), diffusivities used for J_bulk^Cr, J_FLiNaK^Cr(III) and J_surf^Ni",
            "columns [cm^2/s]: f_tj_D_tj_cm2_s = f_tj*D_tj^Cr; f_gb_D_gb_cm2_s = f_gb*D_gb^Cr; f_l_D_l_cm2_s = f_l*D_l^Cr; "
            "dis_term_cm2_s = f_dis^eps/(f_l+f_dis)^(eps-1) * D_dis^Cr (column header as printed); D_eff_Cr_cm2_s = D_eff^Cr; "
            "D_surf_Ni_cm2_s = D_surf^Ni",
            "notes: blank = cell empty in the printed table (the tj/gb/l cells are printed only on the 0 % row; D_surf^Ni is one merged cell "
            "spanning all rows, repeated here). '-' printed for the 0 % dislocation term is left blank. Internal inconsistency: "
            "D_eff for CW equals rho*b^2*D_dis (eps = 1), while the dis_term column equals (rho*b^2)^1.4*D_dis (eps = 1.4); see analysis report s.3.",
        ],
        ["cold_work_pct", "f_tj_D_tj_cm2_s", "f_gb_D_gb_cm2_s", "f_l_D_l_cm2_s", "dis_term_cm2_s", "D_eff_Cr_cm2_s", "D_surf_Ni_cm2_s"],
        [[0, 1.58e-18, 7.28e-16, 1e-15, None, 1.49e-15, 1e-9],
         [10, None, None, None, 1.10e-13, 2.86e-12, 1e-9],
         [30, None, None, None, 1.24e-13, 3.13e-12, 1e-9],
         [50, None, None, None, 2.20e-13, 4.72e-12, 1e-9]],
    )
    # Table 5 -------------------------------------------------------------
    write_csv(
        OUT / "table5_dislocation_density.csv",
        thdr + [
            "table: Table 5 (paper p. 12), dislocation density and lattice parameter from XRD of the as-CW material",
            "columns: cold_work_pct [%]; rho_cm2 = dislocation density [cm^-2]; rho_sd_cm2 [cm^-2]; a_nm = lattice parameter of Ni20Cr [nm]",
            "notes: rho = 1/D^2 from XRD peak broadening. Post-dealloying rho is 'reduced by a factor of 2' (Table S6, SI not available). "
            "Burgers vector used by the paper: b = 2.51e-8 cm.",
        ],
        ["cold_work_pct", "rho_cm2", "rho_sd_cm2", "a_nm"],
        [[10, 4.54e11, 2.75e11, 0.3543], [30, 4.95e11, 2.57e11, 0.3554], [50, 7.49e11, 5.98e11, 0.3555]],
    )


def main() -> None:
    do_tables()
    summ = do_transients()
    print("\nsummary (i in A/cm^2, Q in C/cm^2 as center (lower-upper)):")
    for s in summ:
        print(f"{s['stem']:28s} t={s['t0']:.2f}-{s['t1']:.0f}s  i(1s)={s['i1']:.2e} i(10)={s['i10']:.2e} "
              f"i(100)={s['i100']:.2e} i(900)={s['i1k']:.2e} i(end)={s['i10k']:.2e}  "
              f"Q1k={s['Q1k'][0]:.3g} ({s['Q1k'][1]:.3g}-{s['Q1k'][2]:.3g})  "
              f"Q10k={s['Q10k'][0]:.3g} ({s['Q10k'][1]:.3g}-{s['Q10k'][2]:.3g})  rms={s['rms'][0]:.4f},{s['rms'][1]:.4f}")


if __name__ == "__main__":
    main()
