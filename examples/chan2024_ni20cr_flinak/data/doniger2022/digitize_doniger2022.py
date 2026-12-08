"""Digitise Doniger, Couet & Sridharan, J. Electrochem. Soc. 169, 071502 (2022).

Potentiodynamic polarization of Ni, Fe, Cr, Ni-20Cr and 316L wires in molten
FLiNaK at 700 C, potentials vs a K/K+ dynamic reference electrode (Mo wire,
Doniger's definition: zero-current intercept of the extrapolated K reduction
branch). This is NOT Chan's pseudo-K+/K convention and NOT 600 C: only slopes
and potential differences should be carried to 600 C modelling.

Reproduces every CSV in this folder from the local (copyrighted, untracked)
sources MoltenFLiNaKSalt/papers/doniger2022_polarization/pages_300dpi/p-NN.png
(300 dpi renders; the embedded figure rasters are 300 ppi, so no resampling
loss) plus hand-transcribed Tables I-VI (typed below, checked against
paper.txt and the page renders).

Figures:
* Fig. 4 (p-07): (a) Ni, (b) Fe, (c) Cr; E [V vs K/K+] vs log10|j| [A/cm^2]
* Fig. 5 (p-08 left): Ni eta = 300 mV Tafel fit example, eta [V] vs log10 j
  (black data, red/magenta fitted regions, blue fitted Tafel lines)
* Fig. 7 (p-08 right): Ni-20Cr
* Fig. 9 (p-10): 316L

Method (pixel based):
1. Plot frames (MATLAB box axes) are located from long grey lines near a
   hand-given approximate box. Inward major ticks on all four sides are
   detected by tick length; x: labelled decades (1e-6, 1e-4, 1e-2) plus the
   two frame edges (1e-7, 1e0); y: 0.2 V ticks plus frame edges (0.6, 2.2 V).
   Both mappings are least-squares linear (log10 j vs column; E vs row).
2. Curves are isolated by nearest-reference-colour masks (MATLAB colours),
   cleaned by a 3x3 neighbour-count filter (removes 1-px anti-aliasing seams
   such as red+blue = "purple"). The legend box (and, for Fig. 9, the black
   dashed reference lines and their labels) are excluded.
3. Every vertical and horizontal run of mask pixels contributes its centre as
   a curve point (valid for shallow and steep parts alike). Points are split
   into cathodic (below E_corr), plateau (within half a line width of E_corr)
   and anodic (above) branches, ordered along the branch, lightly median
   smoothed and resampled by arc length. Resampled points farther than 3 px
   from any raw point (occluded by a curve drawn on top) are dropped, never
   interpolated.
4. overlap = 1 marks points within 4 px of a pixel of another curve colour
   (possible half-line-width bias there).

Outputs go next to this script; overlays go to ./check/ (gitignored).
Run:  python examples/chan2024_ni20cr_flinak/data/doniger2022/digitize_doniger2022.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[4]
SRC = ROOT / "MoltenFLiNaKSalt" / "papers" / "doniger2022_polarization"
SRC_REL = SRC.relative_to(ROOT)
OUT = Path(__file__).resolve().parent
CHECK = OUT / "check"

CITE = ("Doniger, Couet & Sridharan, J. Electrochem. Soc. 169, 071502 (2022), "
        "doi:10.1149/1945-7111/ac7a66")
COMMON = [
    f"source_paper: {CITE}",
    "conditions: T = 700 C (NOT 600 C); FLiNaK 46.5-11.5-42 mol% (Materion), baked 250 C/24 h, NOT purified; "
    "Ni crucible and Ni thermocouple sheath in contact with the salt; 0.5 mm wires, area 0.07-0.21 cm^2 (post-test, not per test); "
    "sweep 0.166 mV/s (Cr: 1 mV/s after 5 min); iR-corrected by the authors with Rs = 1.3 Ohm",
    "potential_convention: V vs K/K+ as defined by Doniger (Mo-wire dynamic reference, zero-current intercept of the "
    "extrapolated K reduction branch). NOT Chan's pseudo-K+/K. Absolute potentials must not be transferred to the "
    "600 C Chan frame; use only slopes and potential differences.",
]

REF = {  # MATLAB default colours as rendered
    "red": (235, 25, 25),
    "orange": (240, 150, 30),
    "green": (50, 205, 50),
    "blue": (25, 25, 240),
    "purple": (125, 25, 125),
}


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
def runs(mask1d, gap=1):
    """(start, end) of True runs; indices closer than or equal to `gap` are merged (gap=1: consecutive)."""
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


def write_csv(path: Path, header, columns, rows) -> None:
    with open(path, "w") as f:
        for h in header:
            f.write(f"# {h}\n")
        f.write(",".join(columns) + "\n")
        for r in rows:
            f.write(",".join(_fmt(v) for v in r) + "\n")
    print(f"wrote {path.relative_to(ROOT)}  ({len(rows)} rows)")


def load_page(pg: int) -> np.ndarray:
    return np.asarray(Image.open(SRC / "pages_300dpi" / f"p-{pg:02d}.png").convert("RGB")).astype(int)


def grey_mask(img, vmax=200):
    return (img.max(2) < vmax) & ((img.max(2) - img.min(2)) < 40)


def neighbour_filter(m: np.ndarray, kmin: int = 5, r: int = 1) -> np.ndarray:
    p = np.pad(m.astype(int), r)
    n = sum(p[r + dy: r + dy + m.shape[0], r + dx: r + dx + m.shape[1]]
            for dy in range(-r, r + 1) for dx in range(-r, r + 1))
    return m & (n >= kmin)


def colour_masks(img: np.ndarray, names) -> dict:
    sat = img.max(2) - img.min(2)
    cols = np.array([REF[n] for n in REF])
    d = np.sqrt(((img[..., None, :] - cols[None, None]) ** 2).sum(-1))
    lab = d.argmin(-1)
    dmin = d.min(-1)
    keys = list(REF)
    out = {}
    for n in names:
        if n == "black":
            m = (img.max(2) < 90)
        else:
            m = (lab == keys.index(n)) & (dmin < 95) & (sat > 90)
        if n == "purple":
            # red+blue anti-aliasing seams have the same colour as the purple curve but are only
            # 1-2 px wide: demand a 5x5 neighbourhood that is at least half purple
            out[n] = neighbour_filter(m, kmin=13, r=2)
        else:
            out[n] = neighbour_filter(m)
    return out


# ----------------------------------------------------------------------------
# frame + ticks
# ----------------------------------------------------------------------------
def tick_len(line):
    n = 0
    for v in line:
        if not v:
            break
        n += 1
    return n


def refine_frame(g, cl, cr, rt, rb, w=8):
    """Snap approximate frame edges to the strongest grey line nearby."""
    def best_col(c):
        cs = range(c - w, c + w + 1)
        return max(cs, key=lambda x: g[rt + 20: rb - 20, x].sum())

    def best_row(r):
        rs = range(r - w, r + w + 1)
        return max(rs, key=lambda y: g[y, cl + 20: cr - 20].sum())

    return best_col(cl), best_col(cr), best_row(rt), best_row(rb)


def detect_ticks(g, cl, cr, rt, rb):
    """Inward ticks on bottom+top (x) and left+right (y) frame lines."""
    def side(coords, getter):
        L = np.array([tick_len(getter(c)) for c in coords])
        return [(coords[0] + (s + e) / 2.0, int(L[s: e + 1].max())) for s, e in runs(L >= 4)]

    xs_b = side(np.arange(cl + 4, cr - 3), lambda c: g[rb - 2:: -1, c][:25])
    xs_t = side(np.arange(cl + 4, cr - 3), lambda c: g[rt + 2:, c][:25])
    ys_l = side(np.arange(rt + 4, rb - 3), lambda r: g[r, cl + 2:][:25])
    ys_r = side(np.arange(rt + 4, rb - 3), lambda r: g[r, cr - 2:: -1][:25])
    # keep ticks present on both opposite sides (curves / dashed lines touch only one)
    def both(a, b, tol=2.0):
        out = []
        for p, l in a:
            if any(abs(p - q) <= tol and l2 <= 9 for q, l2 in b) and l <= 9:
                q = min(b, key=lambda t: abs(t[0] - p))[0]
                out.append((p + q) / 2.0)
        return out
    return both(xs_b, xs_t), both(ys_l, ys_r)


def calibrate(img, box, xlim, ylim, xstep, ystep):
    """box = approximate (cl, cr, rt, rb); xlim/ylim = data values at frame edges.
    xstep/ystep = data spacing of the major ticks."""
    g = grey_mask(img)
    cl, cr, rt, rb = refine_frame(g, *box)
    xt, yt = detect_ticks(g, cl, cr, rt, rb)
    # assign values by nearest multiple of the step using the frame mapping
    fx = lambda c: xlim[0] + (c - cl) / (cr - cl) * (xlim[1] - xlim[0])
    fy = lambda r: ylim[1] + (r - rt) / (rb - rt) * (ylim[0] - ylim[1])
    px, vx = [cl, cr], [xlim[0], xlim[1]]
    for c in xt:
        v = round(fx(c) / xstep) * xstep
        if abs(fx(c) - v) < 0.1 * xstep:
            px.append(c)
            vx.append(v)
    py, vy = [rt, rb], [ylim[1], ylim[0]]
    for r in yt:
        v = round(fy(r) / ystep) * ystep
        if abs(fy(r) - v) < 0.1 * ystep:
            py.append(r)
            vy.append(v)
    bx = np.polyfit(px, vx, 1)
    by = np.polyfit(py, vy, 1)
    rx = np.array(vx) - np.polyval(bx, px)
    ry = np.array(vy) - np.polyval(by, py)
    return dict(frame=(cl, cr, rt, rb), bx=bx, by=by, xt=list(zip(px, vx)), yt=list(zip(py, vy)),
                rms_x=float(np.sqrt(np.mean(rx ** 2))), rms_y=float(np.sqrt(np.mean(ry ** 2))))


def legend_box(img, cal):
    """Bounding box of the legend (long grey horizontal lines inside the frame)."""
    g = grey_mask(img)
    cl, cr, rt, rb = cal["frame"]
    rows = []
    for r in range(rt + 8, rb - 8):
        for s, e in runs(g[r, cl + 8: cr - 8]):
            if e - s >= 120:
                rows.append((r, cl + 8 + s, cl + 8 + e))
    if not rows:
        return None
    r0 = min(r for r, _, _ in rows)
    # legend: rows near the top-most long line; take lines within 250 px of it
    sel = [t for t in rows if t[0] - r0 < 250]
    return (min(t[1] for t in sel) - 3, max(t[2] for t in sel) + 3, r0 - 3, max(t[0] for t in sel) + 3)


# ----------------------------------------------------------------------------
# curve extraction
# ----------------------------------------------------------------------------
def run_centres(m: np.ndarray, r0: int, c0: int):
    pts = []
    for j in range(m.shape[1]):
        for s, e in runs(m[:, j], gap=1):
            pts.append((r0 + (s + e) / 2.0, c0 + j))
    for i in range(m.shape[0]):
        for s, e in runs(m[i, :], gap=1):
            pts.append((r0 + i, c0 + (s + e) / 2.0))
    return np.array(pts, float)


def order_resample(pts, sgn_row, n, raw, maxgap=3.0):
    """Order points along a monotone branch and resample by arc length."""
    if len(pts) < 5:
        return np.empty((0, 2))
    r, c = pts[:, 0], pts[:, 1]
    s = (c - c.min()) / max(np.ptp(c), 1) + sgn_row * (r - r.min()) / max(np.ptp(r), 1)
    o = np.argsort(s, kind="stable")
    r, c = r[o], c[o]
    k = 5
    rs = np.array([np.median(r[max(0, i - k): i + k + 1]) for i in range(r.size)])
    cs = np.array([np.median(c[max(0, i - k): i + k + 1]) for i in range(c.size)])
    seg = np.hypot(np.diff(rs), np.diff(cs))
    arc = np.concatenate([[0], np.cumsum(seg)])
    if arc[-1] <= 0:
        return np.empty((0, 2))
    a = np.linspace(0, arc[-1], n)
    rr, cc = np.interp(a, arc, rs), np.interp(a, arc, cs)
    # drop points not supported by raw pixels (occluded stretches)
    keep = []
    for y, x in zip(rr, cc):
        d = np.min(np.hypot(raw[:, 0] - y, raw[:, 1] - x))
        keep.append(d <= maxgap)
    keep = np.array(keep)
    # drop isolated fragments (< 4 consecutive supported points): anti-aliasing debris
    for s0, e0 in runs(keep, gap=1):
        if e0 - s0 + 1 < 4:
            keep[s0: e0 + 1] = False
    return np.column_stack([rr[keep], cc[keep]])


def trace_polcurve(masks, name, cal, excl, n_total=200):
    m = masks[name].copy()
    cl, cr, rt, rb = cal["frame"]
    inner = np.zeros_like(m)
    inner[rt + 8: rb - 7, cl + 8: cr - 7] = True
    m &= inner
    for (x0, x1, y0, y1) in excl:
        m[y0:y1, x0:x1] = False
    ys, xs = np.nonzero(m)
    if ys.size == 0:
        raise RuntimeError(f"no pixels for {name}")
    # line half width from vertical run lengths in the plateau
    raw = run_centres(m[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1], ys.min(), xs.min())
    # E_corr row: median row of the leftmost 3 % of the column span
    cmin = xs.min()
    span = xs.max() - cmin
    left = xs <= cmin + max(8, 0.03 * span)
    r_corr = float(np.median(ys[left]))
    vr = [e - s + 1 for j in np.unique(xs[left]) for s, e in runs(m[:, j], gap=1)]
    hw = max(2.0, (np.median(vr) - 1) / 2.0 + 1.0)
    an = raw[raw[:, 0] < r_corr - hw]
    ca = raw[raw[:, 0] > r_corr + hw]
    pl = raw[np.abs(raw[:, 0] - r_corr) <= hw]
    L = lambda p: (np.ptp(p[:, 0]) + np.ptp(p[:, 1])) if len(p) > 1 else 0.0
    La, Lc, Lp = L(an), L(ca), L(pl)
    tot = La + Lc + Lp
    na = max(20, int(n_total * La / tot))
    nc = max(20, int(n_total * Lc / tot))
    npl = max(10, n_total - na - nc)
    res = {}
    res["anodic"] = order_resample(an, -1, na, raw)
    res["cathodic"] = order_resample(ca, +1, nc, raw)[::-1] if len(ca) else np.empty((0, 2))
    if len(pl):
        # plateau: one point per column bin (row median)
        cols = np.linspace(pl[:, 1].min(), pl[:, 1].max(), npl + 1)
        pp = []
        for a, b in zip(cols[:-1], cols[1:]):
            sel = (pl[:, 1] >= a) & (pl[:, 1] < b + 1e-9)
            if sel.any():
                pp.append((np.median(pl[sel, 0]), np.mean(pl[sel, 1])))
        res["plateau"] = np.array(pp)[::-1]
    else:
        res["plateau"] = np.empty((0, 2))
    res["r_corr"] = r_corr
    res["hw"] = hw
    res["raw"] = raw
    return res


def to_data(cal, rc):
    r, c = rc[:, 0], rc[:, 1]
    return np.polyval(cal["bx"], c), np.polyval(cal["by"], r)


def overlap_flag(masks, name, rc, rad=4):
    other = np.zeros_like(masks[name])
    for k, v in masks.items():
        if k != name:
            other |= v
    out = []
    for r, c in rc:
        r, c = int(round(r)), int(round(c))
        out.append(int(other[r - rad: r + rad + 1, c - rad: c + rad + 1].any()))
    return out


def slope_window(logj, E, lo, hi, ok=None):
    """Least-squares dE/dlog|j| over lo <= E <= hi.
    Returns (slope, n points, fraction of points flagged overlap)."""
    sel = (E >= lo) & (E <= hi)
    frac = float(np.mean(~np.asarray(ok, bool)[sel])) if (ok is not None and sel.any()) else np.nan
    Es = np.sort(E[sel])
    covered = sel.sum() >= 2 and (Es[0] - lo) < 0.025 and (hi - Es[-1]) < 0.025 and np.diff(Es).max() < 0.025
    if sel.sum() < 6 or np.ptp(logj[sel]) < 0.08 or not covered:
        return np.nan, int(sel.sum()), frac
    return float(np.polyfit(logj[sel], E[sel], 1)[0]), int(sel.sum()), frac


# ----------------------------------------------------------------------------
# overlay
# ----------------------------------------------------------------------------
def overlay(img, cal, traces, fname, title, excl=()):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cl, cr, rt, rb = cal["frame"]
    x0, x1, y0, y1 = cl - 20, cr + 20, rt - 20, rb + 20
    fig, ax = plt.subplots(figsize=(14, 10.5), dpi=150)
    ax.imshow(img[y0:y1, x0:x1].astype(np.uint8), extent=(x0, x1, y1, y0), alpha=0.35)
    sty = {"anodic": "o", "cathodic": "s", "plateau": "^"}
    for name, (tr, colr) in traces.items():
        for br in ("cathodic", "plateau", "anodic"):
            p = tr[br]
            if len(p):
                mc = {"red": "darkred", "orange": "saddlebrown", "green": "darkgreen", "blue": "navy",
                      "purple": "darkviolet", "k": "k"}.get(colr, "k")
                ax.plot(p[:, 1], p[:, 0], sty[br], ms=2.4, mfc="none", mec=mc, mew=0.7)
        ax.axhline(tr["r_corr"], color=colr, lw=0.5, ls=":")
    for c, v in cal["xt"]:
        ax.axvline(c, color="cyan", lw=0.5, ymin=0, ymax=0.03)
    for r, v in cal["yt"]:
        ax.axhline(r, color="cyan", lw=0.5, xmin=0, xmax=0.02)
    for (a, b, c, d) in excl:
        ax.add_patch(plt.Rectangle((a, c), b - a, d - c, fill=False, ec="grey", ls="--", lw=0.6))
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.set_title(f"{title}\ncalib rms x={cal['rms_x']:.4f}, y={cal['rms_y']:.4f} (data units); "
                 "o anodic, s cathodic, ^ plateau", fontsize=9)
    CHECK.mkdir(exist_ok=True)
    fig.savefig(CHECK / fname, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------------------
# figures
# ----------------------------------------------------------------------------
# page, approx frame box (cl, cr, rt, rb), material, [(colour, eta_mV)], label
POLFIGS = [
    ("fig4a", 7, (330, 1135, 300, 900), "Ni", [("red", 300), ("orange", 200), ("green", 100)]),
    ("fig4b", 7, (330, 1135, 1078, 1678), "Fe", [("red", 300), ("orange", 200), ("green", 100)]),
    ("fig4c", 7, (330, 1135, 1856, 2456), "Cr", [("red", 300), ("orange", 200)]),
    ("fig7", 8, (1396, 2253, 293, 933), "Ni-20Cr", [("blue", 500), ("purple", 400), ("red", 300)]),
    ("fig9", 10, (280, 1136, 293, 935), "316L", [("blue", 550), ("purple", 500), ("red", 300), ("black", 250)]),
]
# Tables: E_M / E_apparent as printed, per eta (V vs K/K+)
E_TABLE = {
    ("Ni", 100): 1.652, ("Ni", 200): 1.668, ("Ni", 300): 1.639,
    ("Fe", 100): 1.25, ("Fe", 200): 1.258, ("Fe", 300): 1.32,
    ("Cr", 200): 0.85, ("Cr", 300): 0.839,
    ("Ni-20Cr", 300): 1.31, ("Ni-20Cr", 400): 1.322, ("Ni-20Cr", 500): 1.36,
    ("316L", 250): 1.27, ("316L", 300): 1.32, ("316L", 500): 1.28, ("316L", 550): 1.303,
}
# windows (V relative to digitised E_corr) mimicking the Fig. 5 fitted regions
WIN_A = (0.080, 0.130)
WIN_C = (-0.150, -0.050)


def do_polcurves():
    remeasured = {}
    pages = {}
    for key, pg, box, mat, curves in POLFIGS:
        img = pages.setdefault(pg, load_page(pg))
        cal = calibrate(img, box, xlim=(-7.0, 0.0), ylim=(0.6, 2.2), xstep=2.0, ystep=0.2)
        leg = legend_box(img, cal)
        excl = [leg] if leg else []
        masks = colour_masks(img, [c for c, _ in curves] + (["black"] if key == "fig9" else []))
        if key == "fig9":
            # black dashed E_Fe / E_Cr reference lines and their text labels
            cl, cr, rt, rb = cal["frame"]
            bm = masks["black"]
            for r in range(rt + 8, rb - 8):
                if bm[r, cl + 8: cr - 8].sum() > 0.25 * (cr - cl):
                    excl.append((cl, cr, r - 3, r + 4))
            inv_x = lambda v: (v - cal["bx"][1]) / cal["bx"][0]
            inv_y = lambda v: (v - cal["by"][1]) / cal["by"][0]
            for Elo, Ehi in ((1.30, 1.44), (0.86, 0.99)):
                excl.append((int(inv_x(-1.7)), cr, int(inv_y(Ehi)), int(inv_y(Elo))))
        traces = {}
        for colour, eta in curves:
            tr = trace_polcurve(masks, colour, cal, excl)
            traces[f"{colour}"] = (tr, "k" if colour == "black" else colour)
            rows = []
            branches = {}
            for br in ("cathodic", "plateau", "anodic"):
                p = tr[br]
                if not len(p):
                    continue
                lj, E = to_data(cal, p)
                ov = overlap_flag(masks, colour, p)
                branches[br] = (lj, E, np.array(ov) == 0)
                for a, b, o in zip(lj, E, ov):
                    rows.append([br, b, a, 10 ** a, o])
            E_corr = float(np.polyval(cal["by"], tr["r_corr"]))
            lja, Ea, oka = branches["anodic"]
            ba, na, fa = slope_window(lja, Ea - E_corr, *WIN_A, ok=oka)
            ba2, na2, fa2 = slope_window(lja, Ea - E_corr, 0.030, 0.130, ok=oka)
            if "cathodic" in branches:
                ljc, Ec, okc = branches["cathodic"]
                bc, nc, fc = slope_window(ljc, Ec - E_corr, *WIN_C, ok=okc)
            else:
                bc, nc, fc = np.nan, 0, np.nan
            remeasured[(mat, eta)] = dict(E_corr=E_corr, ba=ba, ba2=ba2, bc=bc, na=na, nc=nc, fa=fa, fa2=fa2, fc=fc,
                                          Emax=float(Ea.max()), jmax=float(10 ** lja.max()))
            dE = abs(cal["by"][0])  # V per px
            dX = abs(cal["bx"][0])  # dec per px
            stem = f"{key}_{mat.replace('-', '').lower()}_eta{eta}mV"
            hdr = COMMON + [
                f"figure: Fig. {key[3:]} ({mat}), iR-corrected polarization curve, final overpotential eta = {eta} mV "
                f"(legend colour {colour}); file {SRC_REL}/pages_300dpi/p-{pg:02d}.png, frame cols {cal['frame'][0]}-{cal['frame'][1]}, "
                f"rows {cal['frame'][2]}-{cal['frame'][3]}",
                "axes: x = |j| [A/cm^2], log10 axis 1e-7..1e0 (frame edges); y = E [V vs K/K+ (Doniger)], linear 0.6..2.2 V (frame edges)",
                "calibration_x: log10|j| = a + b*col, fitted to frame edges (1e-7, 1e0) + inward major ticks at 1e-6, 1e-4, 1e-2 "
                f"(cols {', '.join(f'{c:.1f}={v:g}' for c, v in cal['xt'])}); b = {cal['bx'][0]:.6g} dec/px; rms {cal['rms_x']:.4f} dec",
                "calibration_y: E = a + b*row, fitted to frame edges (2.2, 0.6 V) + 0.2 V inward ticks "
                f"(rows {', '.join(f'{r:.1f}={v:.1f}' for r, v in cal['yt'])}); b = {cal['by'][0]:.6g} V/px; rms {cal['rms_y']:.4f} V",
                f"method: colour mask '{colour}' (+3x3 neighbour filter), legend box excluded, run-centre points, "
                "branch split at digitised E_corr +- half line width, arc-length resampling, occluded stretches dropped",
                "columns: branch = cathodic | plateau | anodic; E_V_KK = E [V vs K/K+ Doniger]; log10_abs_j = log10(|j| / A cm^-2); "
                "abs_j_A_cm2 = |j| [A/cm^2] (cathodic branch current is negative in sign); overlap = 1 if within 4 px of another curve colour",
                f"E_corr_digitised_V_KK: {E_corr:.4f} (zero-current row of the drawn curve); table E_M/E_apparent printed: "
                f"{E_TABLE.get((mat, eta), float('nan'))} V",
                f"uncertainty: +-1 px = +-{dE*1000:.1f} mV in E and +-{dX:.4f} dec in log10|j|; point scatter about +-1-2 px on the stroke; "
                f"near E_corr (plateau) the anodic and cathodic strokes merge, |j| there is unresolved (< about 1e-4 A/cm^2); "
                f"where overlap = 1, bias up to half a line width (~{tr['hw']:.0f} px) is possible",
                f"digitised_slopes: anodic dE/dlog|j| over E-E_corr = {WIN_A[0]*1000:.0f}..{WIN_A[1]*1000:.0f} mV: "
                f"{ba*1000:.0f} mV/dec (n={na}, overlap fraction {fa:.2f}); over 30..130 mV: {ba2*1000:.0f} mV/dec (n={na2}, "
                f"overlap fraction {fa2:.2f}); cathodic over {WIN_C[0]*1000:.0f}..{WIN_C[1]*1000:.0f} mV: {bc*1000:.0f} mV/dec "
                f"(n={nc}, overlap fraction {fc:.2f}); nan = window not covered (E gap > 25 mV, e.g. curve hidden under another), < 6 points or < 0.08 decade span",
                "notes: single sweep on a fresh specimen; 30 s hold at the start potential; curves cut by the axis limits are "
                "truncated (e.g. Cr cathodic branches reach the 0.6 V frame).",
            ]
            write_csv(OUT / f"{stem}.csv", hdr, ["branch", "E_V_KK", "log10_abs_j", "abs_j_A_cm2", "overlap"], rows)
        overlay(img, cal, {k: v for k, v in traces.items()}, f"{key}_{mat.replace('-', '').lower()}.png",
                f"Doniger 2022 {key} {mat}", excl)
    return remeasured


def do_fig5():
    """Ni eta = 300 mV Tafel example: drawn blue Tafel lines and red fitted regions."""
    img = load_page(8)
    cal = calibrate(img, (285, 1152, 292, 999), xlim=(-8.0, 0.0), ylim=(-0.4, 0.4), xstep=2.0, ystep=0.1)
    cl, cr, rt, rb = cal["frame"]
    # lines here are only 1-2 px wide: plain channel-difference masks, no neighbour filter
    R, G, B = img[..., 0], img[..., 1], img[..., 2]
    inner = np.zeros(img.shape[:2], bool)
    inner[rt + 8: rb - 7, cl + 8: cr - 7] = True
    blue = (B > 120) & (B - R > 50) & (B - G > 50) & inner
    # fitted regions are drawn in red over the black curve (partly under the blue line)
    fitreg = (R > 150) & (R - G > 80) & (R - B > 30) & inner
    # the blue marker (star) sits at j_o on eta = 0; exclude +-14 px around the densest blue blob near eta=0
    r0 = (0.0 - cal["by"][1]) / cal["by"][0]
    ys, xs = np.nonzero(blue)
    near = np.abs(ys - r0) < 10
    cstar = float(np.median(xs[near])) if near.any() else np.nan
    res = {}
    rows = []
    for br, sel_b, sel_f in (("anodic", ys < r0 - 14, None), ("cathodic", ys > r0 + 14, None)):
        yb, xb = ys[sel_b], xs[sel_b]
        # the arrow "<- j_o" is black; blue text does not exist. Fit eta(logj) and check with logj(eta)
        lj, eta = np.polyval(cal["bx"], xb), np.polyval(cal["by"], yb)
        p = np.polyfit(lj, eta, 1)
        q = np.polyfit(eta, lj, 1)
        res[f"line_{br}"] = dict(slope=p[0], slope_inv=1.0 / q[0], x0=-p[1] / p[0], n=lj.size,
                                 lj=(lj.min(), lj.max()), eta=(eta.min(), eta.max()))
        yf, xf = np.nonzero(fitreg)
        m = (yf < r0 - 5) if br == "anodic" else (yf > r0 + 5)
        ljf, etaf = np.polyval(cal["bx"], xf[m]), np.polyval(cal["by"], yf[m])
        if ljf.size > 5:
            pf = np.polyfit(ljf, etaf, 1)
            qf = np.polyfit(etaf, ljf, 1)
            res[f"region_{br}"] = dict(slope=pf[0], slope_inv=1.0 / qf[0], n=ljf.size,
                                       lj=(ljf.min(), ljf.max()), eta=(etaf.min(), etaf.max()))
    res["star_logj"] = float(np.polyval(cal["bx"], cstar))
    for k in ("line_anodic", "line_cathodic", "region_anodic", "region_cathodic"):
        if k in res:
            d = res[k]
            rows.append([k.split("_")[0], k.split("_")[1], d["slope"] * 1000, d["slope_inv"] * 1000, d["lj"][0], d["lj"][1],
                         d["eta"][0], d["eta"][1], d["n"], d.get("x0", np.nan)])
    hdr = COMMON + [
        f"figure: Fig. 5 (Ni, eta = 300 mV, Tafel fit example), file {SRC_REL}/pages_300dpi/p-08.png left panel, "
        f"frame cols {cl}-{cr}, rows {rt}-{rb}",
        "axes: x = log10(j / A cm^-2), linear -8..0; y = eta [V] = E - E_apparent (1.639 V vs K/K+ from Table II), linear -0.4..0.4",
        f"calibration_x: frame edges (-8, 0) + ticks at -6, -4, -2: cols {', '.join(f'{c:.1f}={v:g}' for c, v in cal['xt'])}; rms {cal['rms_x']:.4f}",
        f"calibration_y: frame edges (0.4, -0.4) + 0.1 V ticks: rows {', '.join(f'{r:.1f}={v:.1f}' for r, v in cal['yt'])}; rms {cal['rms_y']:.4f} V",
        "method: blue pixels (drawn Tafel lines) above / below eta = 0 (excluding +-14 px around the j_o marker) and red "
        "(fitted-region highlight, renders red/purple over black) pixels; straight-line least squares of eta on log10 j "
        "(slope) and of log10 j on eta (slope_inv); the two bracket the true line slope",
        "columns: kind = line (blue Tafel line) | region (red fitted data region); branch; slope_mV_dec = d eta / d log10 j "
        "[mV/dec]; slope_inv_mV_dec = 1/(d log10 j / d eta) [mV/dec]; logj_min/max, eta_min/max_V = extent of the pixels used; "
        "n_px; logj_at_eta0 = line intercept with eta = 0 (log10 A/cm^2)",
        f"printed labels in the figure: beta_a = 9.6 mV/dec (R^2 0.995), beta_c = -37.8 mV/dec (R^2 0.96), j_o = 107.0 uA/cm^2 "
        f"(log10 = {np.log10(107e-6):.3f}); digitised j_o marker at log10 j = {res['star_logj']:.3f}",
        "uncertainty: slope +-5 % (line pixel width 3-5 px over a 0.5-1.5 decade span; the two regressions bracket it)",
    ]
    write_csv(OUT / "fig5_ni_eta300mV_tafel_lines.csv", hdr,
              ["kind", "branch", "slope_mV_dec", "slope_inv_mV_dec", "logj_min", "logj_max", "eta_min_V", "eta_max_V", "n_px",
               "logj_at_eta0"], rows)
    # overlay
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 8), dpi=110)
    x0, x1, y0, y1 = cl - 20, cr + 20, rt - 20, rb + 20
    ax.imshow(img[y0:y1, x0:x1].astype(np.uint8), extent=(x0, x1, y1, y0), alpha=0.5)
    for br in ("anodic", "cathodic"):
        d = res[f"line_{br}"]
        lj = np.linspace(d["x0"] - 0.3, d["lj"][1] + 0.3, 50)
        eta = d["slope"] * (lj - d["x0"])
        ax.plot((lj - cal["bx"][1]) / cal["bx"][0], (eta - cal["by"][1]) / cal["by"][0], "c-", lw=0.8)
        if f"region_{br}" in res:
            g = res[f"region_{br}"]
            ax.add_patch(plt.Rectangle(((g["lj"][0] - cal["bx"][1]) / cal["bx"][0], (g["eta"][1] - cal["by"][1]) / cal["by"][0]),
                                       (g["lj"][1] - g["lj"][0]) / cal["bx"][0], (g["eta"][0] - g["eta"][1]) / cal["by"][0],
                                       fill=False, ec="m", lw=0.8))
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.set_title("Doniger Fig. 5: fitted lines (cyan) over drawn blue Tafel lines; magenta boxes = red-region extent", fontsize=9)
    CHECK.mkdir(exist_ok=True)
    fig.savefig(CHECK / "fig5_ni_tafel.png", bbox_inches="tight")
    plt.close(fig)
    return res


# ----------------------------------------------------------------------------
# tables (typed from paper.pdf / paper.txt; exactly as printed)
# ----------------------------------------------------------------------------
TABLES = {
    # material: (table, page, E column name, rows[eta, eta_start, eta_finish, E_QRE, E_QRE_sd, E_M, E_M_sd, ba, R2a, bc, R2c, jo], avg)
    "Ni": ("II", "p-06", "E_Ni2+/Ni", [
        (100, -284, 109, 1.895, 0.004, 1.652, 0.004, 8.8, 99.5, -40.3, 63.4, 97.6),
        (200, -295, 203, 1.908, 0.001, 1.668, 0.001, 10.4, 99.6, -58.5, 86.1, 177.7),
        (300, -301, 296, 1.879, 0.006, 1.639, 0.006, 9.6, 99.5, -37.8, 96.0, 107.0)],
        ("1.89 +- 0.01", "1.65 +- 0.01", "9.6 +- 0.7", "-50 +- 10", "130 +- 40")),
    "Fe": ("III", "p-08", "E_Fe2+/Fe", [
        (100, -236, 163, 1.644, 0.017, 1.25, 0.02, 11.7, 99.7, -37.0, 90.8, 376.5),
        (200, -225, 267, 1.638, 0.007, 1.258, 0.007, 9.0, 98.9, -35.6, 92.0, 278.6),
        (300, -249, 334, 1.67, 0.03, 1.32, 0.03, 17.5, 99.0, -42.8, 38.7, 1055.9)],
        ("1.65 +- 0.01", "1.29 +- 0.03", "13 +- 4", "-38 +- 3", "330 +- 50 (footnote a: eta = 300 mV j_o excluded as outlier)")),
    "Cr": ("IV", "p-09", "E_Cr2+/Cr", [
        (200, -223, 197, 1.67, 0.02, 0.85, 0.02, 12.9, 98.5, -46.5, 97.7, 1470.3),
        (300, -230, 304, 1.687, 0.009, 0.839, 0.009, 12.8, 98.1, -42.5, 98.0, 956.1)],
        ("1.68 +- 0.01", "0.842 +- 0.003", "12.85 +- 0.09", "-45 +- 2", "1200 +- 300")),
    "Ni-20Cr": ("V", "p-09", "E_apparent", [
        (300, -178, 337, 1.72, 0.07, 1.31, 0.07, 39.0, 98.6, -14.7, 96.6, 433.7),
        (400, -189, 433, 1.849, 0.007, 1.322, 0.007, 55.4, 99.6, -8.2, 97.8, 331.6),
        (500, -73, 530, 1.67, 0.02, 1.36, 0.02, 39.2, 99.8, -8.6, 97.6, 239.8)],
        ("1.7 +- 0.1", "1.33 +- 0.02", "45 +- 8", "-10 +- 3", "340 +- 80")),
    "316L": ("VI", "p-11", "E_apparent", [
        (250, -238, 311, 1.68, 0.02, 1.27, 0.02, 16.7, 99.1, -39.3, 97.0, 358.9),
        (300, -224, 374, 1.65, 0.03, 1.32, 0.03, 16.5, 99.8, -60.3, 97.9, 1605.7),
        (500, -208, 491, 1.73, 0.02, 1.28, 0.02, 19.0, 99.3, -66.0, 93.0, 320.0),
        (550, -213, 562, 1.653, 0.008, 1.303, 0.008, 12.1, 97.3, -29.0, 94.3, 123.5)],
        ("1.68 +- 0.03", "1.29 +- 0.02", "16 +- 2", "-50 +- 20", "600 +- 500")),
}


def do_tables(rem, fig5):
    thdr = COMMON + [
        "method: typed from the printed tables (paper.txt cross-checked against the 300 dpi page renders); printed columns exactly as printed",
    ]
    fig_of = {"Ni": "4a", "Fe": "4b", "Cr": "4c", "Ni-20Cr": "7", "316L": "9"}
    for mat, (tab, page, ecol, rows, avg) in TABLES.items():
        out = []
        for r in rows:
            eta = r[0]
            d = rem.get((mat, eta), {})
            f5a = f5c = np.nan
            if mat == "Ni" and eta == 300:
                f5a = fig5["line_anodic"]["slope"] * 1000
                f5c = fig5["line_cathodic"]["slope"] * 1000
            out.append(list(r) + [r[7] * 10, r[9] * 10, f5a, f5c,
                                  d.get("ba", np.nan) * 1000, d.get("ba2", np.nan) * 1000, d.get("bc", np.nan) * 1000,
                                  d.get("E_corr", np.nan), d.get("fa2", np.nan)])
        write_csv(
            OUT / f"table{tab}_{mat.replace('-', '').lower()}_tafel.csv",
            thdr + [
                f"table: Table {tab} ({page}), electrochemical parameters for {mat} from linear fitting of iRs-corrected polarization curves, FLiNaK 700 C",
                f"printed average row: E_QRE {avg[0]} V; {ecol} {avg[1]} V; beta_a {avg[2]} mV/dec; beta_c {avg[3]} mV/dec; j_o {avg[4]} uA/cm^2",
                "printed columns: eta_mV (nominal final overpotential), eta_start_mV, eta_finish_mV [mV]; E_QRE_V, E_QRE_sd_V [V vs K/K+]; "
                f"E_M_V, E_M_sd_V = {ecol} [V vs K/K+] (in practice the zero-current potential of the sweep, i.e. E_corr); "
                "beta_a_printed_mV_dec, beta_c_printed_mV_dec [mV/dec as printed]; R2a_pct, R2c_pct [%]; j_o_uA_cm2 [uA/cm^2] "
                "(intersection of the two Tafel lines at E_corr = a corrosion current, not an exchange current)",
                "added columns: beta_a_x10 / beta_c_x10 = printed x 10 (the printed slopes are 10x smaller than the lines drawn in Fig. 5); "
                "fig5_line_beta_a/c_mV_dec = slope of the drawn blue Tafel line in Fig. 5 (only exists for Ni eta = 300 mV); "
                f"dig_beta_a_80_130mV / dig_beta_a_30_130mV / dig_beta_c_m150_m50mV = least-squares dE/dlog10|j| [mV/dec] of the digitised "
                "points of the "
                f"Fig. {fig_of[mat]} curve over those E - E_corr windows (Fig. 5's fitted regions span about +80..+127 and -51..-153 mV); "
                "E_corr_digitised_V = zero-current potential of the digitised curve [V vs K/K+]; dig_overlap_frac_30_130mV = fraction of the "
                "anodic 30..130 mV window points lying within 4 px of another curve (possible half-line-width bias; 0 = clean)",
                "notes: the authors' own fit windows are known only for Ni eta = 300 (Fig. 5), so the digitised slopes are local slopes, "
                "not re-fits of the authors' regions. Cathodic branches are close to a limiting current, so their 'slopes' are not Tafel slopes.",
            ],
            ["eta_mV", "eta_start_mV", "eta_finish_mV", "E_QRE_V", "E_QRE_sd_V", "E_M_V", "E_M_sd_V", "beta_a_printed_mV_dec",
             "R2a_pct", "beta_c_printed_mV_dec", "R2c_pct", "j_o_uA_cm2", "beta_a_x10_mV_dec", "beta_c_x10_mV_dec",
             "fig5_line_beta_a_mV_dec", "fig5_line_beta_c_mV_dec", "dig_beta_a_80_130mV_mV_dec", "dig_beta_a_30_130mV_mV_dec",
             "dig_beta_c_m150_m50mV_mV_dec", "E_corr_digitised_V", "dig_overlap_frac_30_130mV"],
            out,
        )
    write_csv(
        OUT / "tableI_salt_composition.csv",
        thdr + [
            "table: Table I (p-04), composition of the FLiNaK used (major elements ICP-OES, traces ICP-MS), ug/g",
            "columns: element; conc_ug_g, conc_sd_ug_g [ug/g] as printed",
            "notes: the Li and K entries look swapped (expected Li ~78000, K ~398000 ug/g for 46.5-11.5-42 mol% LiF-NaF-KF); kept as printed.",
        ],
        ["element", "conc_ug_g", "conc_sd_ug_g"],
        [["Li", 405000, 6000], ["K", 75000, 3000], ["Na", 69000, 3000], ["Fe", 78, 5], ["S", 54, 3], ["P", 9.9, 0.7],
         ["Ca", 9, 18], ["Al", 8.7, 0.5], ["Ni", 4.0, 0.2], ["Cr", 2.7, 0.2], ["Mo", 0.7, 0.1], ["Mn", 0.7, 0.0]],
    )


def main():
    fig5 = do_fig5()
    rem = do_polcurves()
    do_tables(rem, fig5)
    print("\nFig. 5 (Ni eta=300):")
    for k, v in fig5.items():
        if isinstance(v, dict):
            print(f"  {k:16s} slope={v['slope']*1000:7.1f} mV/dec  inv={v['slope_inv']*1000:7.1f}  logj {v['lj'][0]:.2f}..{v['lj'][1]:.2f} "
                  f"eta {v['eta'][0]:.3f}..{v['eta'][1]:.3f}  x0={v.get('x0', float('nan')):.3f}")
    print(f"  star logj {fig5['star_logj']:.3f}")
    print("\nDigitised curves:")
    for (mat, eta), d in rem.items():
        print(f"  {mat:8s} eta={eta:3d}  Ecorr={d['E_corr']:.3f} (table {E_TABLE.get((mat, eta))})  ba[80-130]={d['ba']*1000:6.0f} "
              f"ba[30-130]={d['ba2']*1000:6.0f} (ov {d['fa2']:.2f})  bc={d['bc']*1000:6.0f} mV/dec  Emax={d['Emax']:.3f} jmax={d['jmax']:.2e}")


if __name__ == "__main__":
    main()
