"""Digitise experimental data from Chan et al., J. Electrochem. Soc. 170, 081502 (2023).

"Corrosion Electrochemistry of Chromium in Molten FLiNaK Salt at 600 degC".

Reproduces every CSV in this folder from the local (gitignored, copyrighted)
figure files in ``MoltenFLiNaKSalt/papers/chan2023_cr/``.  Run from the repo root:

    python examples/chan2024_ni20cr_flinak/data/chan2023/digitize_chan2023.py [panel ...]

Method (pixel based, no eyeballing):
  1. Axis calibration: tick marks are detected automatically as short dark runs
     in a pixel row/column just outside (or inside) the plot frame.  Known tick
     values are assigned to them and a linear (or log10-linear) pixel->data map
     is fitted by least squares; the fit residual is reported.
  2. Curve extraction: a colour mask isolates each curve.  Curves that are
     single valued in x (time series) are reduced column by column (median of
     the masked pixels, plus the min/max envelope for noisy traces).  Curves
     that fold back (LSV peak, CV loops) are followed by a direction-aware
     "centroid marching" tracer that bridges dash gaps and occlusions.
  3. Resampling: traced paths are resampled to ~200 points by arc length in
     pixel space, then mapped to data units.
  4. Overlays of the extracted points on the source crops are written to
     ``check/`` (gitignored; they contain publisher pixels).

Only numpy, scipy, matplotlib and Pillow are needed.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

REPO = Path(__file__).resolve().parents[4]
SRC = REPO / "MoltenFLiNaKSalt" / "papers" / "chan2023_cr"
FIG = SRC / "figures"
SI = SRC / "supplements" / "SI_images"
OUT = Path(__file__).resolve().parent
CHECK = OUT / "check"

CITATION = (
    "Chan, Romanovskaia, Romanovski, Sur, Hong, Hosemann, Scully, "
    "J. Electrochem. Soc. 170, 081502 (2023), doi:10.1149/1945-7111/ace8c0 (CC BY 4.0)"
)

# --------------------------------------------------------------------------
# image helpers
# --------------------------------------------------------------------------

_CACHE: dict[Path, np.ndarray] = {}


def load(path: Path) -> np.ndarray:
    """RGB image as int array (H, W, 3)."""
    if path not in _CACHE:
        _CACHE[path] = np.asarray(Image.open(path).convert("RGB")).astype(int)
    return _CACHE[path]


def rel(path: Path) -> str:
    return str(path.relative_to(REPO))


def _runs(mask1d: np.ndarray) -> list[tuple[float, int]]:
    """Centres and widths of True runs in a 1-D boolean array."""
    m = np.concatenate([[False], mask1d, [False]]).astype(int)
    d = np.diff(m)
    starts = np.where(d == 1)[0]
    ends = np.where(d == -1)[0]
    return [((s + e - 1) / 2.0, e - s) for s, e in zip(starts, ends)]


def detect_ticks(img, axis: str, line: int, lo: int, hi: int, offset: int,
                 thr: int = 120, maxw: int = 6) -> np.ndarray:
    """Tick centres (pixels) along an axis.

    axis='x': ticks cross the pixel row ``line+offset``, searched in columns lo..hi.
    axis='y': ticks cross the pixel column ``line+offset``, searched in rows lo..hi.
    """
    g = img.mean(axis=2)
    prof = g[line + offset, lo:hi] if axis == "x" else g[lo:hi, line + offset]
    return np.array([c + lo for c, w in _runs(prof < thr) if w <= maxw])


@dataclass
class Axis:
    """Pixel -> data map fitted to tick marks.  ``log``: data = 10**(a*px+b)."""

    pix: np.ndarray
    val: np.ndarray
    log: bool = False
    a: float = field(init=False)
    b: float = field(init=False)
    resid_px: float = field(init=False)

    def __post_init__(self):
        self.pix = np.asarray(self.pix, float)
        self.val = np.asarray(self.val, float)
        if len(self.pix) != len(self.val):
            raise ValueError(f"tick/value count mismatch: {self.pix} vs {self.val}")
        y = np.log10(self.val) if self.log else self.val
        self.a, self.b = np.polyfit(self.pix, y, 1)
        pred_px = (y - self.b) / self.a
        self.resid_px = float(np.max(np.abs(pred_px - self.pix)))

    def __call__(self, px):
        y = self.a * np.asarray(px, float) + self.b
        return 10.0 ** y if self.log else y

    def inv(self, v):
        y = np.log10(v) if self.log else np.asarray(v, float)
        return (y - self.b) / self.a

    @property
    def per_px(self) -> float:
        """Data units (or decades for log axes) per pixel."""
        return abs(self.a)

    def describe(self, name: str) -> str:
        kind = "log10" if self.log else "linear"
        unit = "decade" if self.log else "unit"
        ticks = ", ".join(f"{v:g}@{p:.1f}px" for p, v in zip(self.pix, self.val))
        return (f"{name}: {kind}; ticks {ticks}; max tick residual "
                f"{self.resid_px:.2f} px; {self.per_px:.4g} {unit}/px")


def ticks_axis(img, axis, line, lo, hi, offset, values, log=False, thr=120,
               maxw=6, drop=()):
    """Detect ticks and pair them with ``values`` (in pixel order)."""
    t = detect_ticks(img, axis, line, lo, hi, offset, thr=thr, maxw=maxw)
    t = np.array([x for i, x in enumerate(t) if i not in drop])
    if len(t) != len(values):
        raise RuntimeError(f"expected {len(values)} ticks, found {len(t)}: {t}")
    ax = Axis(t, values, log=log)
    if ax.resid_px > 2.0:      # a mis-detected tick (e.g. the curve crossing the search line)
        raise RuntimeError(f"tick fit residual {ax.resid_px:.1f} px: {ax.describe('axis')}")
    return ax


# --------------------------------------------------------------------------
# colour masks
# --------------------------------------------------------------------------

def chan(img):
    r, g, b = img[..., 0], img[..., 1], img[..., 2]
    return r, g, b


def mask_dark(img, thr=110):
    return img.mean(axis=2) < thr


def mask_rgb(img, ref, tol):
    """Pixels within Euclidean RGB distance ``tol`` of ``ref``."""
    d = np.sqrt(((img - np.asarray(ref)[None, None, :]) ** 2).sum(axis=2))
    return d < tol


def restrict(mask, x0=None, x1=None, y0=None, y1=None, exclude=()):
    """Zero the mask outside [x0,x1)x[y0,y1) and inside each exclude box."""
    m = np.zeros_like(mask)
    H, W = mask.shape
    x0 = 0 if x0 is None else x0
    y0 = 0 if y0 is None else y0
    x1 = W if x1 is None else x1
    y1 = H if y1 is None else y1
    m[y0:y1, x0:x1] = mask[y0:y1, x0:x1]
    for (a, b, c, d) in exclude:
        m[b:d, a:c] = False
    return m


def drop_small(mask, min_px=4):
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return mask
    sizes = ndimage.sum(mask, lab, index=np.arange(1, n + 1))
    keep = np.zeros(n + 1, bool)
    keep[1:] = sizes >= min_px
    return keep[lab]


def drop_edge_bits(mask, zones, max_px=60):
    """Remove small connected blobs that lie entirely inside one of the ``zones`` boxes."""
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    out = mask.copy()
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        ys, xs = sl
        size = (lab[sl] == k).sum()
        if size > max_px:
            continue
        for (a, b, c, d) in zones:
            if xs.start >= a and xs.stop <= c and ys.start >= b and ys.stop <= d:
                out[lab == k] = False
                break
    return out


# --------------------------------------------------------------------------
# curve extraction
# --------------------------------------------------------------------------

def columns(mask, x0, x1, reduce="median"):
    """Column-wise reduction of a mask.  Returns x, y_med, y_top, y_bot, n."""
    xs, ym, yt, yb, nn = [], [], [], [], []
    for x in range(x0, x1):
        ys = np.nonzero(mask[:, x])[0]
        if len(ys) == 0:
            continue
        xs.append(x)
        ym.append(np.median(ys) if reduce == "median" else ys.mean())
        yt.append(ys.min())
        yb.append(ys.max())
        nn.append(len(ys))
    return (np.array(xs, float), np.array(ym, float), np.array(yt, float),
            np.array(yb, float), np.array(nn))


def march(mask, start, direction, step=3.0, radius=4.0, max_gap=14.0,
          cone_deg=75.0, max_steps=20000, stop=None, inertia=0.5, max_turns=0, turn_gap=8.0):
    """Follow a thin curve in ``mask`` from ``start`` (x, y) along ``direction``.

    At each step the centroid of unvisited mask pixels in an annulus/cone ahead of
    the current point is taken as the next point.  The search radius grows up to
    ``max_gap`` to bridge dash gaps and occlusions.  Pixels near the path are
    marked visited so the tracer does not turn back on itself.
    ``max_turns`` > 0 allows that many hairpin reversals: when nothing lies ahead,
    the nearest unvisited pixel within ``turn_gap`` in any direction is taken.
    Returns an (N, 2) array of (x, y) pixel coordinates.
    """
    turns = 0
    H, W = mask.shape
    ys, xs = np.nonzero(mask)
    pts = np.stack([xs, ys], 1).astype(float)
    visited = np.zeros(len(pts), bool)
    p = np.asarray(start, float)
    d = np.asarray(direction, float)
    d /= np.linalg.norm(d)
    path = [p.copy()]
    cosc = np.cos(np.radians(cone_deg))
    for _ in range(max_steps):
        v = pts - p
        dist = np.hypot(v[:, 0], v[:, 1])
        near = dist < radius * 0.9
        visited |= near
        found = False
        r = radius + step
        while r <= max_gap + step:
            sel = (~visited) & (dist < r) & (dist > 0.5)
            if sel.any():
                vv = v[sel]
                cosang = (vv @ d) / np.maximum(dist[sel], 1e-9)
                ok = cosang > cosc
                if ok.any():
                    tgt = vv[ok].mean(axis=0)
                    n = np.linalg.norm(tgt)
                    if n > 0.5:
                        nd = tgt / n
                        d = inertia * d + (1 - inertia) * nd
                        d /= np.linalg.norm(d)
                        p = p + nd * min(step, n)
                        found = True
                        break
            r += step
        if not found and turns < max_turns:
            sel = (~visited) & (dist < turn_gap) & (dist > 0.5)
            if sel.any():
                j = np.argmin(np.where(sel, dist, np.inf))
                nd = v[j] / dist[j]
                d = nd
                p = pts[j].copy()
                turns += 1
                found = True
        if not found:
            break
        path.append(p.copy())
        if stop is not None and stop(p):
            break
        if not (0 <= p[0] < W and 0 <= p[1] < H):
            break
    return np.array(path)


def resample(path, n=200):
    """Resample an ordered pixel path to ``n`` points equally spaced in arc length."""
    path = np.asarray(path, float)
    seg = np.hypot(*np.diff(path, axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    keep = np.concatenate([[True], seg > 1e-9])
    s, path = s[keep], path[keep]
    t = np.linspace(0, s[-1], n)
    return np.stack([np.interp(t, s, path[:, 0]), np.interp(t, s, path[:, 1])], 1)


def smooth_path(path, w=3):
    if w <= 1 or len(path) < 2 * w:
        return path
    k = np.ones(w) / w
    out = path.copy()
    for j in range(2):
        pad = np.concatenate([np.full(w, path[0, j]), path[:, j], np.full(w, path[-1, j])])
        out[:, j] = np.convolve(pad, k, mode="same")[w:-w]
    return out


def resample_x(x, y, n=200, log=False):
    """Resample a single-valued y(x) (pixel units) onto n evenly spaced x."""
    xi = np.linspace(x.min(), x.max(), n)
    return xi, np.interp(xi, x, y)


# --------------------------------------------------------------------------
# output helpers
# --------------------------------------------------------------------------

def write_csv(name, header_lines, colnames, cols, fmt="%.6g"):
    OUT.mkdir(parents=True, exist_ok=True)
    arr = np.column_stack(cols)
    with open(OUT / name, "w") as f:
        f.write(f"# source: {CITATION}\n")
        for h in header_lines:
            f.write(f"# {h}\n")
        f.write(",".join(colnames) + "\n")
        for row in arr:
            f.write(",".join((fmt % v) if np.isfinite(v) else "" for v in row) + "\n")
    print(f"  wrote {name} ({len(arr)} rows)")


def read_csv(name):
    """Read one of the CSVs written here into {column: array} (string columns kept as str)."""
    lines = [ln.rstrip("\n") for ln in open(OUT / name) if not ln.startswith("#")]
    cols = lines[0].split(",")
    data = [ln.split(",") for ln in lines[1:]]
    out = {}
    for j, c in enumerate(cols):
        vals = [r[j] for r in data]
        try:
            out[c] = np.array([float(v) if v != "" else np.nan for v in vals])
        except ValueError:
            out[c] = np.array(vals)
    return out


def overlay(name, img, box, series, scale=1):
    """Save the crop ``box`` (x0,y0,x1,y1) with pixel series drawn on top.

    series: list of (xpix, ypix, colour) with pixel coords in the full image.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    CHECK.mkdir(parents=True, exist_ok=True)
    x0, y0, x1, y1 = box
    crop = img[y0:y1, x0:x1].astype(np.uint8)
    h, w = crop.shape[:2]
    dpi = 100
    fig = plt.figure(figsize=(w * scale / dpi, h * scale / dpi), dpi=dpi)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(crop, extent=(x0 - 0.5, x1 - 0.5, y1 - 0.5, y0 - 0.5), alpha=0.55)
    for xs, ys, c in series:
        ax.plot(xs, ys, ".", ms=2.2 * scale, color=c, alpha=0.9)
    ax.set_xlim(x0 - 0.5, x1 - 0.5)
    ax.set_ylim(y1 - 0.5, y0 - 0.5)
    ax.axis("off")
    fig.savefig(CHECK / name, dpi=dpi)
    plt.close(fig)


# --------------------------------------------------------------------------
# common colour classes (tuned on the publisher jpgs; see check/ overlays)
# --------------------------------------------------------------------------

def is_teal(img):
    r, g, b = chan(img)
    return (g - r > 45) & (b - r > 45) & (np.abs(g - b) < 30) & (g < 200)


def is_blue(img):
    r, g, b = chan(img)
    return (b - r > 55) & (b - g > 22) & (r < 140)


def is_orange(img):
    r, g, b = chan(img)
    return (r > 200) & (g > 100) & (g < 215) & (b < g - 35) & (r - b > 100)


def is_red(img):
    r, g, b = chan(img)
    return (r > 190) & (g < 120) & (b < 120)


def unc_line(ax_x: Axis, ax_y: Axis, halfwidth_px=1.5):
    """Digitisation uncertainty: line half-width + calibration residual, in data units."""
    ex = (halfwidth_px + ax_x.resid_px) * ax_x.per_px
    ey = (halfwidth_px + ax_y.resid_px) * ax_y.per_px
    return ex, ey


# --------------------------------------------------------------------------
# Fig. 4a: 1 mV/s LSV on Cr after 1 h OCP
# --------------------------------------------------------------------------

def fig4a():
    print("Fig 4a")
    img = load(FIG / "Figure 4.jpg")
    # frame: x 115.5 .. 947.5, y 15.5 .. 687.5 (detected long dark lines)
    ax_x = ticks_axis(img, "x", 688, 100, 960, 8, [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1e0, 1e1], log=True)
    ax_y = ticks_axis(img, "y", 115, 5, 670, -8, list(np.round(np.arange(2.2, -0.01, -0.2), 2)))
    legend = (120, 70, 525, 195)
    labels = (740, 150, 950, 450)
    rE = lambda E: int(round(ax_y.inv(E)))
    # cathodic branch (orange): single valued in x
    m = restrict(is_orange(img), 116, 947, rE(0.935), rE(0.50), exclude=[legend, labels])
    m = drop_small(m, 6)
    xs, ym, *_ = columns(m, 116, 947)
    cat = np.stack([xs, ym], 1)[::-1]            # sweep order: high |i| (0.56 V) -> OCP
    # anodic charge-transfer branch (blue): single valued in x
    m = restrict(is_blue(img), 116, 947, rE(1.06), rE(0.90), exclude=[legend, labels])
    m = drop_small(m, 6)
    xs, ym, *_ = columns(m, 116, 947)
    ct = np.stack([xs, ym], 1)
    # mass-transport branch (teal): folds back at the peak -> marching tracer
    mt_mask = drop_small(restrict(is_teal(img), 116, 947, rE(2.1), rE(0.99), exclude=[legend, labels]), 6)
    ys, xs_ = np.nonzero(mt_mask[rE(1.06):rE(0.99)])
    i0 = np.argmax(xs_)                           # right-most teal pixel near the peak
    start = (xs_[i0], ys[i0] + rE(1.06))
    mt = march(mt_mask, start, (-1, 0), step=2.0, radius=3.0, max_gap=16)
    mt = smooth_path(mt, 3)
    # Tafel-fit line (red dashes) beyond the data: gives the plotted beta_a
    rm = restrict(is_red(img), 700, 945, rE(1.3), rE(1.0))
    yy, xx = np.nonzero(rm)
    slope_px = np.polyfit(xx, yy, 1)[0]
    beta_a = slope_px * ax_y.a / ax_x.a * 1000   # mV/decade
    print(f"  plotted anodic Tafel line slope = {beta_a:.1f} mV/dec")

    branches = [("cathodic", -1, cat), ("CT", 1, ct), ("MT", 1, mt)]
    ex, ey = unc_line(ax_x, ax_y)
    rows = []
    for k, (name, sgn, p) in enumerate(branches):
        q = resample(p, 200)
        E = ax_y(q[:, 1])
        i = ax_x(q[:, 0])
        for e, ii in zip(E, i):
            rows.append((k, e, ii, sgn * ii))
    rows = np.array(rows)
    # derived features
    ctE, cti = ax_y(ct[:, 1]), ax_x(ct[:, 0])
    mtE, mti = ax_y(mt[:, 1]), ax_x(mt[:, 0])
    ipk_all = np.concatenate([cti, mti[:15]])
    Epk_all = np.concatenate([ctE, mtE[:15]])
    k = np.argmax(ipk_all)
    low = mtE < 1.10
    kmin = np.argmin(np.where(low, mti, np.inf))
    ocp = ax_y(np.median(cat[-20:, 1]))
    feats = (f"features: OCP ~ {ocp:.3f} V; peak i = {ipk_all[k]:.3g} A/cm2 at E = {Epk_all[k]:.3f} V; "
             f"post-peak minimum i = {mti[kmin]:.3g} A/cm2 at E = {mtE[kmin]:.3f} V; "
             f"MT i at 1.2 V = {np.interp(1.2, mtE[mtE > 1.1], mti[mtE > 1.1]):.3g}, "
             f"at 1.4 V = {np.interp(1.4, *zip(*sorted(zip(mtE[mtE > 1.1], mti[mtE > 1.1])))):.3g}, "
             f"at 1.85 V = {np.interp(1.85, *zip(*sorted(zip(mtE[mtE > 1.1], mti[mtE > 1.1])))):.3g} A/cm2; "
             f"plotted anodic Tafel-fit line slope = {beta_a:.1f} mV/dec (red dashes)")
    print("  " + feats)
    write_csv(
        "fig4a_lsv_1mVs.csv",
        [
            "figure: Fig. 4a (paper p.5), figures/Figure 4.jpg, left panel",
            "experiment: pure Cr in unpurified FLiNaK, 600 C, LSV at 1 mV/s from OCP-0.4 V upward after 1 h OCP",
            "columns: branch (0=cathodic [orange], 1=charge-transfer [blue], 2=mass-transport [teal]); "
            "E_V_K (V vs pseudo K+/K); i_abs_A_cm2 (|i|, A/cm^2, as plotted on log axis); "
            "i_signed_A_cm2 (negative on the cathodic branch)",
            "row order = sweep order (cathodic from 0.56 V to OCP, then anodic); ~200 points per branch "
            "resampled by arc length",
            "axes: x log10 |i|, y linear E",
            ax_x.describe("x calibration"),
            ax_y.describe("y calibration"),
            f"uncertainty (1.5 px line half-width + tick residual): E +/- {ey*1000:.1f} mV, "
            f"log10|i| +/- {ex:.3f} decade (+/-{(10**ex-1)*100:.0f}%)",
            feats,
            "peak caveat: the CT/MT junction (peak tip) is hidden for ~10 px under the red Tafel dash and the grey "
            "E_peak arrow head; the visible maximum (above) is a lower bound. The tip lies near 1.02 V, ~0.09 A/cm2 "
            "(pixel ~665,360); the 'after 1 h OCP' LSV of Fig. 7b (same conditions, possibly the same run) gives 0.083 A/cm2 at 1.024 V",
            "notes: as-measured curve (not iR / cathodic / iL corrected; compare Fig. S2); near OCP |i| on "
            "the log axis is dominated by the net-current sign change; the horizontal teal segment at the "
            "peak lies under the black dashed Nernst line and was bridged by the tracer; the reference "
            "electrode drifted ~100-150 mV after anodic tests (SI Fig. S1)",
        ],
        ["branch", "E_V_K", "i_abs_A_cm2", "i_signed_A_cm2"],
        [rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]],
    )
    overlay("fig4a_lsv_1mVs.png", img, (100, 0, 960, 700),
            [(cat[:, 0], cat[:, 1], "k"), (ct[:, 0], ct[:, 1], "m"), (mt[:, 0], mt[:, 1], "r")])
    return feats



# --------------------------------------------------------------------------
# generic time-series extraction
# --------------------------------------------------------------------------

def timeseries(img, ax_x, ax_y, mask, x0, x1):
    """Column-wise median trace and min/max envelope of a single-valued curve."""
    xs, ym, yt, yb, n = columns(mask, x0, x1)
    t = ax_x(xs)
    return t, ax_y(ym), ax_y(yt), ax_y(yb), xs, ym, yt, yb


def ts_csv(name, header, t, i, ihi, ilo, tcol="t_s", icol="i_A_cm2"):
    write_csv(name, header, [tcol, icol, icol.replace("i_", "i_env_max_"), icol.replace("i_", "i_env_min_")],
              [t, i, np.maximum(ihi, ilo), np.minimum(ihi, ilo)])


# --------------------------------------------------------------------------
# Fig. 4b,c: potentiostatic holds at +0.95 V (700 s) and +1.20 V (1000 s)
# --------------------------------------------------------------------------

def fig4bc():
    print("Fig 4b,c")
    img = load(FIG / "Figure 4.jpg")
    out = {}
    specs = [
        # name, left-axis col, bottom row, y tick search, y values, excludes, E, stated
        ("b", 1222, 343, (10, 350), [0.05, 0.025, 0.0, -0.025, -0.05],
         [(1594, 30, 1805, 140), (1240, 200, 1505, 258), (1225, 20, 1300, 75)],
         0.95, "inset: dm = 2.0 mg/cm2, Q = 8.123 C/cm2, n_eff = 1.641"),
        ("c", 1216, 714, (380, 720), [0.30, 0.25, 0.20, 0.15, 0.10, 0.05, 0.0, -0.05],
         [(1566, 452, 1778, 568), (1245, 606, 1505, 662), (1232, 395, 1295, 460)],
         1.20, "inset: dm = 9.6 mg/cm2, Q = 32.96 C/cm2, n_eff = 2.456"),
    ]
    for tag, col, row, (ylo, yhi), yvals, excl, E, stated in specs:
        ax_x = ticks_axis(img, "x", row, 1200, 2070, 7, list(np.arange(0, 1001, 100.0)))
        ax_y = ticks_axis(img, "y", col, ylo, yhi, -7, yvals)
        top = int(ax_y.inv(yvals[0])) - 5
        m = restrict(mask_dark(img, 120), col + 2, 2060, top, row - 1, exclude=excl)
        m = drop_small(m, 3)
        t, i, ihi, ilo, xs, ym, yt, yb = timeseries(img, ax_x, ax_y, m, col + 2, 2060)
        Q = np.trapezoid(i, t)
        ex, ey = unc_line(ax_x, ax_y, 1.0)
        feats = f"integrated charge of digitised median trace Q = {Q:.2f} C/cm2 over {t[0]:.0f}-{t[-1]:.0f} s ({stated})"
        if tag == "c":
            # film-onset step: steepest drop of a 15 s smoothed trace between 200 and 500 s
            tt = np.arange(5, 995, 1.0)
            ii = np.interp(tt, t, i)
            k = np.ones(15) / 15
            sm = np.convolve(ii, k, mode="same")
            d = np.gradient(sm, tt)
            w = (tt > 200) & (tt < 500)
            ts = tt[w][np.argmin(d[w])]
            pre = np.mean(ii[(tt > 250) & (tt < 320)])
            post = np.mean(ii[(tt > 345) & (tt < 365)])
            feats += (f"; initial spike i_max = {i.max():.3f} A/cm2 at t = {t[np.argmax(i)]:.1f} s; "
                      f"minimum {i[t < 100].min():.3f} at {t[t < 100][np.argmin(i[t < 100])]:.0f} s; "
                      f"step drop (film onset) at t = {ts:.0f} s from mean {pre:.3f} (250-320 s) to "
                      f"{post:.3f} A/cm2 (345-365 s); i(1000 s) = {i[-5:].mean():.4f} A/cm2")
        else:
            feats += f"; mean i = {np.mean(i):.4f} A/cm2, trace ends at {t[-1]:.0f} s"
        print("  " + feats)
        ts_csv(f"fig4{tag}_hold_{E:.2f}V.csv",
               [f"figure: Fig. 4{tag} (paper p.5), figures/Figure 4.jpg, right {'top' if tag=='b' else 'bottom'} panel",
                f"experiment: pure Cr, potentiostatic hold at +{E:.2f} V vs pseudo K+/K, FLiNaK 600 C, {'700' if tag=='b' else '1000'} s",
                "columns: t_s (s); i_A_cm2 (A/cm^2, column-wise median of the trace pixels); "
                "i_env_max/min (top/bottom of the plotted trace in that pixel column: noise envelope)",
                "sampling: one row per pixel column (~1.2 s)",
                "axes: linear/linear",
                ax_x.describe("x calibration"), ax_y.describe("y calibration"),
                f"uncertainty: t +/- {ex:.1f} s, i +/- {ey*1000:.1f} mA/cm^2 (1 px + tick residual) on the median; "
                "noise envelope given separately",
                feats,
                "notes: current not iR corrected; exposed area not stated in the paper; the stated Q and n_eff do not "
                "reproduce from the plotted trace (see PROVENANCE.md)"],
               t, i, ihi, ilo)
        overlay(f"fig4{tag}_hold.png", img, (1180, 0 if tag == "b" else 380, 2070, 360 if tag == "b" else 740),
                [(xs, ym, "r"), (xs, yt, "c"), (xs, yb, "c")], scale=1)
        out[tag] = feats
    return out


# --------------------------------------------------------------------------
# log-log hold transients: SI image6 (1 ks holds) and SI image5 (50 h holds)
# --------------------------------------------------------------------------

def _loglog_panel(img, spec, fname, header_extra, check_box):
    (xline, xlo, xhi, xoff, xvals, xthr), (yline, ylo, yhi, yoff, yvals, ythr), plot, excl = spec
    ax_x = ticks_axis(img, "x", xline, xlo, xhi, xoff, xvals, log=True, thr=xthr)
    ax_y = ticks_axis(img, "y", yline, ylo, yhi, yoff, yvals, log=True, thr=ythr)
    x0, y0, x1, y1 = plot
    r, g, b = chan(img)
    ink = mask_dark(img, 110) & ~(b - r > 40)      # black trace only (drop blue markers/labels)
    m = drop_small(restrict(ink, x0, x1, y0, y1, exclude=excl), 12)
    # top/right frames carry inward tick marks: drop small blobs lying wholly within 10 px of them
    m = drop_edge_bits(m, [(x0, y0, x1, y0 + 10), (x1 - 10, y0, x1, y1)])
    t, i, ihi, ilo, xs, ym, yt, yb = timeseries(img, ax_x, ax_y, m, x0, x1)
    ex, ey = unc_line(ax_x, ax_y, 1.0)
    hdr = header_extra + [
        "columns: t_s (s); i_A_cm2 (A/cm^2, column-wise median of trace pixels, i.e. median in log space); "
        "i_env_max/min (upper/lower extent of the plotted ink in that pixel column: noise envelope)",
        "sampling: one row per pixel column (log-spaced in t)",
        "axes: log10 t, log10 |i|",
        ax_x.describe("x calibration"), ax_y.describe("y calibration"),
        f"uncertainty on the median trace: log10 t +/- {ex:.3f}, log10 i +/- {ey:.3f} decade "
        f"(+/-{(10**ey-1)*100:.0f}%) (1 px + tick residual); where the trace is a dense noise band the "
        "median is only a band centre and the envelope is the meaningful quantity",
    ]
    return ax_x, ax_y, t, i, ihi, ilo, xs, ym, yt, yb, hdr


def si_image6():
    print("SI image6 (1 ks holds)")
    img = load(SI / "image6.png")
    dec = [1.0, 10.0, 100.0, 1000.0]
    ydec = [1.0, 0.1, 0.01, 1e-3, 1e-4]
    specs = {
        "a": (((436, 80, 610, 6, dec, 120), (90, 15, 445, -6, ydec, 120)),
              (92, 27, 598, 436), [(95, 355, 442, 430), (95, 30, 150, 70)], 1.08,
              "label in figure: charge-transfer controlled regime, ~1.49 um of Cr expected to dissolve"),
        "b": (((431, 700, 1225, 6, dec, 120), (711, 15, 440, -6, ydec, 120)),
              (714, 28, 1212, 430), [(718, 355, 1060, 428), (718, 30, 775, 70)], 1.80,
              "label in figure: mass-transport controlled regime, ~19 um of Cr expected to dissolve"),
    }
    res = {}
    for tag, (axes, plot, excl, E, lab) in specs.items():
        spec = (axes[0], axes[1], plot, excl)
        ax_x, ax_y, t, i, ihi, ilo, xs, ym, yt, yb, hdr = _loglog_panel(img, spec, None, [], None)
        Q = np.trapezoid(i, t)
        feats = f"integral of median trace Q = {Q:.2f} C/cm2 ({t[0]:.2f}-{t[-1]:.0f} s)"
        if tag == "b":
            w = (t > 100) & (t < 300)
            k = np.argmax(i[w]); tpk, ipk = t[w][k], i[w][k]
            # collapse: first t after the plateau where i < 0.5 * plateau
            after = (t > tpk) & (i < 0.5 * ipk)
            tc = t[after][0]
            spikes = []
            late = (t > tc + 15) & (t < 700)
            tt, ii = t[late], ihi[late]
            base = np.median(i[late])
            for j in range(1, len(tt) - 1):
                if ii[j] > 2.5 * base and ii[j] >= ii[j - 1] and ii[j] >= ii[j + 1]:
                    if not spikes or tt[j] - spikes[-1][0] > 15:
                        spikes.append((tt[j], ii[j]))
            feats += (f"; plateau max {ipk:.3f} A/cm2 at {tpk:.0f} s; collapse (i < half plateau) at t = {tc:.0f} s; "
                      f"post-collapse median {base:.3f} A/cm2; spikes (t s, i A/cm2): "
                      + ", ".join(f"({a:.0f}, {b:.3f})" for a, b in spikes)
                      + f"; i at 1 s = {i[0]:.3f}, at ~1000 s = {i[-3:].mean():.4f}")
        else:
            feats += f"; i at 1 s = {i[0]:.4f}, at 100 s = {np.interp(2, np.log10(t), i):.4f}, at ~1000 s = {i[-3:].mean():.4f} A/cm2; min envelope {ilo.min():.2e}"
        print("  " + feats)
        ts_csv(f"si_figS5_1ks_hold_{E:.2f}V.csv",
               [f"figure: SI 'Figure S5' 1 ks holds (second figure labelled S5 in the SI), panel ({tag}), supplements/SI_images/image6.png",
                f"experiment: pure Cr, potentiostatic hold at +{E:.2f} V vs pseudo K+/K for 1000 s, FLiNaK 600 C",
                lab] + hdr + [feats,
                "notes: not iR corrected; exposed area not stated; the +1.80 V 1 ks run differs from the first 1000 s "
                "of the 50 h +1.80 V run (si_figS5_50h_hold_1.80V.csv): poor run-to-run reproducibility"],
               t, i, ihi, ilo)
        overlay(f"si_image6_{tag}.png", img, (plot[0] - 30, 0, plot[2] + 10, 470),
                [(xs, yt, "c"), (xs, yb, "c"), (xs, ym, "r")])
        res[tag] = feats
    return res


def si_image5():
    print("SI image5 (50 h holds)")
    img = load(SI / "image5.png")
    specs = {
        "a": ((324, 60, 480, 5, [1, 10, 100, 1e3, 1e4, 1e5], 120), (73, 10, 330, -5, [1.0, 0.1, 0.01], 120),
              (76, 21, 473, 323), [(346, 85, 357, 168), (357, 110, 440, 170), (78, 280, 232, 322), (78, 22, 120, 60)],
              0.18, "label: cathodic regime; 'current overload' arrow at the end; grey dashed line = 'cathodically dominated'"),
        "b": ((329, 570, 975, 5, [1, 10, 100, 1e3, 1e4, 1e5], 120),
              (579, 10, 335, -5, [1e2, 1e1, 1.0, 0.1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8], 120),
              (581, 19, 967, 328), [(585, 281, 848, 323), (583, 20, 720, 75), (830, 20, 967, 75)],
              1.08, "labels: 'anodically dominated' (red dashed arrow) then 'cathodically dominated' (grey dashed); "
              "charge-transfer controlled regime, ~27.9 um of Cr expected to dissolve"),
        "c": ((331, 1060, 1480, 4, [1, 10, 100, 1e3, 1e4, 1e5], 180), (1075, 10, 340, -4, [1.0, 0.1, 0.01], 180),
              (1078, 24, 1467, 330), [(1080, 280, 1360, 328), (1078, 24, 1130, 62), (1245, 85, 1420, 122)],
              1.80, "labels: 'anodically dominated'; blue marker 'CrF3 saturation' at ~1.2e3 s; "
              "mass-transfer controlled regime, ~4 mm of Cr expected to dissolve"),
    }
    res = {}
    for tag, (xa, ya, plot, excl, E, lab) in specs.items():
        spec = (xa, ya, plot, excl)
        ax_x, ax_y, t, i, ihi, ilo, xs, ym, yt, yb, hdr = _loglog_panel(img, spec, None, [], None)
        if tag == "c":
            w = (t > 2e3) & (t < 1.5e5)
            sl, ic = np.polyfit(np.log10(t[w]), np.log10(i[w]), 1)
            feats = (f"i(1 s) = {i[0]:.3f}, i(1173 s) = {np.interp(np.log10(1173), np.log10(t), i):.3f}, "
                     f"i(1e4 s) = {np.interp(4, np.log10(t), i):.3f}, i(1e5 s) = {np.interp(5, np.log10(t), i):.3f} A/cm2; "
                     f"log-log slope of median trace over 2e3-1.5e5 s = {sl:.3f} (paper: -0.259 after saturation)")
        elif tag == "b":
            feats = (f"i(1 s) = {i[0]:.3f}, median i(100 s) = {np.interp(2, np.log10(t), i):.3f}; envelope minimum "
                     f"{ilo.min():.1e} A/cm2; trace ends at {t[-1]:.3g} s; sign change (anodic->cathodic) marked at "
                     "~1.4e4 s in the figure; |i| is plotted, sign is NOT recoverable from the plot except from the labels")
        else:
            feats = (f"|i| ~ {np.median(i[(t > 5) & (t < 500)]):.3f} A/cm2 over 5-500 s; overload at t = {t[-1]:.3g} s "
                     f"(i up to {ihi.max():.2f})")
        print("  " + feats)
        ts_csv(f"si_figS5_50h_hold_{E:.2f}V.csv",
               [f"figure: SI Figure S5 (50 h potentiostatic holds), panel ({tag}), supplements/SI_images/image5.png",
                f"experiment: pure Cr, potentiostatic hold at +{E:.2f} V vs pseudo K+/K up to 50 h, FLiNaK 600 C", lab]
               + hdr + [feats, "notes: |i| on log axis; not iR corrected; exposed area not stated"],
               t, i, ihi, ilo, icol="i_abs_A_cm2")
        overlay(f"si_image5_{tag}.png", img, (plot[0] - 20, 0, plot[2] + 10, 345),
                [(xs, yt, "c"), (xs, yb, "c"), (xs, ym, "r")], scale=2)
        res[tag] = feats
    return res


# --------------------------------------------------------------------------
# Fig. 7a: 50 h OCP transient; Fig. 7b: LSV after 1 h and after 50 h OCP
# --------------------------------------------------------------------------

def fig7a():
    print("Fig 7a")
    img = load(FIG / "Figure 7.jpg")
    ax_x = ticks_axis(img, "x", 701, 100, 900, 6, list(np.arange(0, 51, 5.0)))
    ax_y = ticks_axis(img, "y", 114, 60, 710, -6, list(np.round(np.arange(2.0, 0.39, -0.1), 2)))
    r, g, b = chan(img)
    blue = (b - r > 100) & (b - g > 40)
    orange = is_orange(img)
    rE = lambda E: int(round(ax_y.inv(E)))
    win = dict(x0=116, x1=888, y0=rE(1.62), y1=rE(0.86))
    mb = drop_small(restrict(blue, **win), 10)
    mo = drop_small(restrict(orange, **win), 10)
    xb, yb_, *_ = columns(mb, 116, 888)
    xo, yo_, *_ = columns(mo, 116, 888)
    tb, Eb = ax_x(xb), ax_y(yb_)
    to, Eo = ax_x(xo), ax_y(yo_)
    t = np.concatenate([to, tb]); E = np.concatenate([Eo, Eb])
    ph = np.concatenate([np.zeros(len(to)), np.ones(len(tb))])
    o = np.argsort(t, kind="stable")
    t, E, ph = t[o], E[o], ph[o]
    ex, ey = unc_line(ax_x, ax_y, 2.0)

    def at(tt):
        return np.interp(tt, t, E)
    jump = np.gradient(np.interp(np.arange(7, 12, 0.05), t, E), 0.05)
    tj = np.arange(7, 12, 0.05)[np.argmax(jump)]
    feats = (f"E(0) = {E[0]:.3f} V; CT->MT colour switch at t = {tb.min():.2f} h (E = {at(tb.min()):.3f} V); "
             f"E(8.5 h) = {at(8.5):.3f}; steepest rise at t = {tj:.2f} h; E(10 h) = {at(10):.3f}; E(11 h) = {at(11):.3f}; "
             f"E(18 h) = {at(18):.3f}; E(20 h) = {at(20):.3f}; E(25 h) = {at(25):.3f}; "
             f"E(29.5 h) = {at(29.5):.3f}; E(40 h) = {at(40):.3f}; E(50 h) = {E[-1]:.3f} V")
    print("  " + feats)
    write_csv("fig7a_ocp_50h.csv",
              ["figure: Fig. 7a (paper p.8), figures/Figure 7.jpg, left panel",
               "experiment: pure Cr at open circuit in unpurified FLiNaK, 600 C, 50 h static immersion",
               "columns: t_h (hours); E_V_K (V vs pseudo K+/K, column-wise median of the trace); "
               "regime (0 = orange 'CT' segment, 1 = blue 'MT' segment, as coloured by the authors)",
               "sampling: one row per pixel column (~3.9 min)",
               "axes: linear/linear",
               ax_x.describe("x calibration"), ax_y.describe("y calibration"),
               f"uncertainty: t +/- {ex*60:.0f} min, E +/- {ey*1000:.0f} mV (2 px trace half-width + tick residual)",
               feats,
               "notes: reference drift after 50 h OCP ~10 mV (SI Fig. S1c); horizontal Nernst/HF lines of the figure not digitised; "
               "arrows cross the trace at ~29 h and ~33 h but are grey/teal and are rejected by the colour mask"],
              ["t_h", "E_V_K", "regime"], [t, E, ph])
    overlay("fig7a_ocp.png", img, (100, 60, 900, 720),
            [(xo, yo_, "k"), (xb, yb_, "r")])
    return feats


def _erase_line(mask, p0, p1, half=2.5):
    """Clear mask pixels within ``half`` px of the segment p0-p1 (x, y)."""
    H, W = mask.shape
    yy, xx = np.mgrid[0:H, 0:W]
    p0 = np.asarray(p0, float); p1 = np.asarray(p1, float)
    d = p1 - p0; L2 = d @ d
    tt = np.clip(((xx - p0[0]) * d[0] + (yy - p0[1]) * d[1]) / L2, 0, 1)
    dist = np.hypot(xx - (p0[0] + tt * d[0]), yy - (p0[1] + tt * d[1]))
    out = mask.copy()
    out[dist < half] = False
    return out


def fig7b():
    print("Fig 7b")
    img = load(FIG / "Figure 7.jpg")
    ax_x = ticks_axis(img, "x", 690, 1160, 1940, 6, [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1, 10, 100], log=True)
    ax_y = ticks_axis(img, "y", 1174, 40, 700, -6, list(np.round(np.arange(3.4, -0.01, -0.2), 2)))
    r, g, b = chan(img)
    legend = (1618, 228, 1910, 312)
    boxes = [(1722, 395, 1915, 522)]
    blue = (b - r > 60) & (b - g > 25) & (r < 150)
    red = (r > 200) & (r - g > 55) & (r - b > 55)      # incl. faint anti-aliased tip
    mb = restrict(blue, 1176, 1929, 54, 689, exclude=[legend] + boxes)
    # the blue diagonal arrow (same colour as the 50 h curve): fit it where it is alone and erase it
    band = restrict(mb, 1380, 1470, int(ax_y.inv(1.70)), int(ax_y.inv(0.80)))
    yy, xx = np.nonzero(band)
    kx = np.polyfit(yy, xx, 1)
    ytop, ybot = int(ax_y.inv(1.95)), int(ax_y.inv(0.70))
    p0 = (np.polyval(kx, ytop), ytop); p1 = (np.polyval(kx, ybot), ybot)
    mb = drop_small(_erase_line(mb, p0, p1, 2.6), 8)
    mr = drop_small(restrict(red, 1176, 1929, 54, 689, exclude=[legend] + boxes), 8)

    def ends(m):
        ys, xs = np.nonzero(m)
        return ys, xs

    out, feats = {}, {}
    for tag, m, lab in [("1h", mr, "red"), ("50h", mb, "blue")]:
        ys, xs = ends(m)
        # cathodic end = right-most pixel in the lower (lower-E) part; anodic end = top-most pixel
        lowE = ys > np.percentile(ys, 50)
        kc = np.argmax(np.where(lowE, xs, -1))
        ka = np.argmin(ys)
        cat = march(m, (xs[kc], ys[kc]), (-1, -0.3), step=2.0, radius=3.0, max_gap=14)
        ano = march(m, (xs[ka], ys[ka]), (0, 1), step=2.0, radius=3.0, max_gap=14,
                    max_turns=1 if tag == "1h" else 0)
        cat, ano = smooth_path(cat, 3), smooth_path(ano, 3)
        ano = ano[::-1]                                   # sweep order: OCP -> high E
        out[tag] = (cat, ano)
        Ec, ic = ax_y(cat[:, 1]), ax_x(cat[:, 0])
        Ea, ia = ax_y(ano[:, 1]), ax_x(ano[:, 0])
        ocp = ax_y(np.median(np.concatenate([cat[-10:, 1], ano[:10, 1]])))
        f = f"{tag}: OCP ~ {ocp:.3f} V; cathodic end {Ec[0]:.3f} V at {ic[0]:.3g} A/cm2; anodic end {Ea[-1]:.3f} V at {ia[-1]:.3g} A/cm2"
        if tag == "1h":
            w = Ea < 1.10
            k = np.argmax(np.where(w, ia, -1))
            k2 = k + np.argmin(np.where(Ea[k:] < 1.15, ia[k:], np.inf))
            f += (f"; peak {ia[k]:.3g} A/cm2 at {Ea[k]:.3f} V; post-peak minimum {ia[k2]:.3g} A/cm2 at {Ea[k2]:.3f} V")
        else:
            f += f"; anodic i at 2.0 V = {np.interp(2.0, *zip(*sorted(zip(Ea, ia)))):.3g}, at 2.5 V = {np.interp(2.5, *zip(*sorted(zip(Ea, ia)))):.3g} A/cm2"
        feats[tag] = f
        print("  " + f)
        rows = []
        for k_, (sgn, p) in enumerate([(-1, cat), (1, ano)]):
            q = resample(p, 200)
            for e, ii in zip(ax_y(q[:, 1]), ax_x(q[:, 0])):
                rows.append((k_, e, ii, sgn * ii))
        rows = np.array(rows)
        ex, ey = unc_line(ax_x, ax_y, 1.5)
        write_csv(f"fig7b_lsv_after_{tag}_ocp.csv",
                  [f"figure: Fig. 7b (paper p.8), figures/Figure 7.jpg, right panel, {lab} curve ('After {tag.replace('h', ' h')} OCP')",
                   "experiment: pure Cr, LSV (scan rate not restated for Fig. 7b; methods: 1 mV/s from OCP-0.4 V) after "
                   f"{tag.replace('h', ' h')} at OCP, FLiNaK 600 C",
                   "columns: branch (0 = cathodic, 1 = anodic); E_V_K (V vs pseudo K+/K); i_abs_A_cm2 (|i|, A/cm^2); "
                   "i_signed_A_cm2 (negative on the cathodic branch)",
                   "row order: cathodic branch from its most negative E up to OCP, then anodic branch from OCP upward; "
                   "200 points per branch (arc length); near OCP the two branches overlap on the plot",
                   "axes: x log10 |i|, y linear E",
                   ax_x.describe("x calibration"), ax_y.describe("y calibration"),
                   f"uncertainty: E +/- {ey*1000:.0f} mV, log10|i| +/- {ex:.3f} decade",
                   f,
                   "notes: as measured; for the 50 h curve a blue diagonal arrow of identical colour crossing at "
                   "~3e-4 A/cm2, 1.78 V was fitted and erased (3 px gap bridged); reference drift ~10 mV after 50 h OCP, "
                   "~100-150 mV after anodic LSV (SI Fig. S1)"],
                  ["branch", "E_V_K", "i_abs_A_cm2", "i_signed_A_cm2"],
                  [rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]])
    overlay("fig7b_lsv.png", img, (1160, 40, 1940, 700),
            [(out["1h"][0][:, 0], out["1h"][0][:, 1], "k"), (out["1h"][1][:, 0], out["1h"][1][:, 1], "m"),
             (out["50h"][0][:, 0], out["50h"][0][:, 1], "k"), (out["50h"][1][:, 0], out["50h"][1][:, 1], "c"),
             ([p0[0], p1[0]], [p0[1], p1[1]], "y")])
    return feats


# --------------------------------------------------------------------------
# Fig. 5d: CV 0-600 mV vs OCP at 10 mV/s, cycles 1-5 (film hysteresis)
# --------------------------------------------------------------------------

def _fig5_masks(img):
    r, g, b = chan(img)
    s_ = img.max(axis=2) - img.min(axis=2)
    gg = img.mean(axis=2)
    return {
        1: (s_ < 30) & (gg < 135),                                  # dark grey (also black arrows!)
        2: (r > 215) & (g > 170) & (b < 140) & (r - b > 100),        # gold
        3: (b > 200) & (b - g > 60) & (r < 110),                     # blue
        4: (g - r > 70) & (g - b > 35),                              # green
        5: (b > 215) & (r - g > 25) & (b - g > 45) & (r > 140),      # violet
    }


def fig5d():
    print("Fig 5d")
    img = load(FIG / "Figure 5.jpg")
    ax_x = ticks_axis(img, "x", 855, 580, 1400, 5, [0, 100, 200, 300, 400, 500, 600, 700.0])
    ax_y = ticks_axis(img, "y", 592, 450, 870, -5, [150, 125, 100, 75, 50, 25, 0, -25.0])
    masks = _fig5_masks(img)
    legend = (615, 478, 775, 632)
    il_label = (855, 775, 915, 850)     # 'i_L' text; its violet arrow is erased separately below
    il_arrow = [(915, 800, 945, 780), (938, 766, 966, 777)]
    px = lambda V: int(round(ax_x.inv(V)))
    py = lambda i: int(round(ax_y.inv(i)))
    rows, feats_c, ser = [], {}, []
    cc = {1: "k", 2: "orange", 3: "b", 4: "g", 5: "m"}
    # linear branch reference: top run of cycle 5 (drawn on top of all others) at 50-500 mV
    masks[5] = _erase_line(masks[5], (917, 799), (948, 772), 3.0)
    m5 = drop_small(restrict(masks[5], 594, 1330, 470, 853, exclude=[legend, il_label, il_arrow[1]]), 10)
    xs5, _, yt5, _, _ = columns(m5, px(50), px(500))
    lin_a, lin_b = np.polyfit(ax_x(xs5), ax_y(yt5 + 2.0), 1)
    for cyc in range(1, 6):
        m = restrict(masks[cyc], 594, 1330, 470, 853, exclude=[legend, il_label, il_arrow[1]])
        if cyc == 1:   # grey class also catches the black arrows: keep the only region where cycle 1 is visible
            m = restrict(m, px(420), px(605), py(120), py(40))
        m = drop_small(m, 10)
        pts = []
        for x in range(595, 1330):
            runs_ = [(c, w) for c, w in _runs(m[:, x]) if w >= 2]
            for rank, (c, w) in enumerate(runs_):
                pts.append((x, c, c - (w - 1) / 2, c + (w - 1) / 2, rank, len(runs_)))
        pts = np.array(pts)
        V = ax_x(pts[:, 0]); I = ax_y(pts[:, 1])
        Itop = ax_y(pts[:, 2]); Ibot = ax_y(pts[:, 3])
        for r_ in zip(np.full(len(V), cyc), V, I, Itop, Ibot, pts[:, 4], pts[:, 5]):
            rows.append(r_)
        # features
        away = I < lin_a * V + lin_b - 8          # visibly below the linear branch = after film formation
        hi = V > 150
        k = np.argmax(np.where(hi, I, -np.inf))
        apex = (V[k], I[k])
        bottom = pts[:, 4] == pts[:, 5] - 1       # lowest run in its column
        w = bottom & away & (V > 450) & (V < 560)
        plateau = np.median(I[w]) if w.any() else np.nan
        Vrej = V[away & hi].min() if (away & hi).any() else np.nan
        if cyc == 1:
            plateau = np.nan    # cycle-1 return plateau is hidden under cycles 2-5
        feats_c[cyc] = (apex, plateau, Vrej)
        print(f"  cycle {cyc}: highest visible point ({apex[0]:.0f} mV, {apex[1]:.1f} mA/cm2); lowest-run median "
              f"450-560 mV = {plateau:.1f} mA/cm2; leftmost point below the linear branch = {Vrej:.0f} mV")
        ser.append((pts[:, 0], pts[:, 1], cc[cyc]))
    rows = np.array(rows)
    ex, ey = unc_line(ax_x, ax_y, 2.0)
    feats = "; ".join(f"cycle {c}: highest visible point ({a[0]:.0f} mV, {a[1]:.1f} mA/cm2), return-plateau "
                      f"(lowest run, 450-560 mV) {p:.1f} mA/cm2, leftmost departure from linear branch ~{v:.0f} mV"
                      for c, (a, p, v) in feats_c.items())
    feats += (f"; linear branch (cycle-5 top run, 50-500 mV): i = {lin_a:.4f}*V + {lin_b:.2f} mA/cm2 "
              f"(apparent resistance {1/lin_a:.2f} ohm cm2)")
    write_csv("fig5d_cv_cycles1-5.csv",
              ["figure: Fig. 5d (paper p.7), figures/Figure 5.jpg, middle bottom panel",
               "experiment: pure Cr, CV 0 -> +600 mV vs OCP -> 0 at 10 mV/s, cycles 1-5 (OCP ~0.92 V vs pseudo K+/K; "
               "window 0.92-1.52 V per Fig. 5b), FLiNaK 600 C",
               "representation: visible centreline runs, NOT ordered loops. For each cycle colour and each pixel column "
               "every separate run of that colour is listed. The plotted lines are ~4-5 px thick with markers, and later cycles "
               "are drawn over earlier ones, so each cycle is only partly visible",
               "columns: cycle (1-5); V_mV_vs_OCP (mV); i_mA_cm2 (run centre, mA/cm^2); i_top/i_bottom (vertical extent of the "
               "run: large on steep segments); run_rank (0 = topmost run of this colour in the column); n_runs (runs in the column)",
               "reading guide: forward scan = linear branch up to the apex, then the drop (film formation); return scan = the "
               "lowest run (limiting-current plateau) until it rises back to the linear branch; the linear branch of cycles 1-4 "
               "is hidden under cycle 5 (they coincide within line width)",
               "axes: linear/linear",
               ax_x.describe("x calibration"), ax_y.describe("y calibration"),
               f"uncertainty on run centres: V +/- {ex:.0f} mV, i +/- {ey:.1f} mA/cm^2 (2 px + tick residual)",
               feats,
               "notes: cycle 1 (grey) shares its colour class with the black arrows, so it is kept only in 420-605 mV, "
               "40-120 mA/cm2, where its apex/drop is visible; its return plateau is hidden. Cycles 6-10 are not plotted "
               "(see fig5ef_film_charge_iL_per_cycle.csv). The violet i_L label arrow touching the cycle-5 plateau at ~290-300 mV was erased (plateau bottom edge lost over ~25 px there). The red dash-dot 'Tafel fit' is not digitised"],
              ["cycle", "V_mV_vs_OCP", "i_mA_cm2", "i_top_mA_cm2", "i_bottom_mA_cm2", "run_rank", "n_runs"],
              [rows[:, k] for k in range(7)])
    overlay("fig5d_cv.png", img, (580, 450, 1400, 880), ser, scale=2)
    return feats_c, (lin_a, lin_b)



# --------------------------------------------------------------------------
# marker (scatter) extraction
# --------------------------------------------------------------------------

def marker_centroids(mask, xcentres, halfw=10, y0=0, y1=None, open_px=5, fill=False, min_px=20, close_px=3):
    """Centroid of the largest marker blob near each expected x position.

    Thin connector lines are removed by a binary opening of size ``open_px``.
    Returns arrays (xc, yc, area) with NaN where no blob is found.
    """
    m = mask.copy()
    if fill:
        m = ndimage.binary_fill_holes(ndimage.binary_closing(m, np.ones((close_px, close_px))))
    if open_px > 1:
        m = ndimage.binary_opening(m, np.ones((open_px, open_px)))
    y1 = m.shape[0] if y1 is None else y1
    out = []
    for xc in xcentres:
        a, b = int(xc - halfw), int(xc + halfw + 1)
        sub = np.zeros_like(m)
        sub[y0:y1, a:b] = m[y0:y1, a:b]
        lab, n = ndimage.label(sub)
        if n == 0:
            out.append((np.nan, np.nan, 0))
            continue
        sizes = ndimage.sum(sub, lab, index=np.arange(1, n + 1))
        k = int(np.argmax(sizes)) + 1
        if sizes[k - 1] < min_px:
            out.append((np.nan, np.nan, 0))
            continue
        cy, cx = ndimage.center_of_mass(sub, lab, k)
        out.append((cx, cy, sizes[k - 1]))
    return np.array(out).T


# --------------------------------------------------------------------------
# Fig. 5e,f: film charge / thickness and iL / boundary layer per CV cycle (10 cycles)
# --------------------------------------------------------------------------

def fig5ef():
    print("Fig 5e,f")
    img = load(FIG / "Figure 5.jpg")
    cyc = np.arange(1, 11.0)
    # (e)
    ax_xe = ticks_axis(img, "x", 391, 1480, 1975, 6, list(cyc))
    ax_Q = ticks_axis(img, "y", 1498, 5, 400, -5, [2.2, 2.0, 1.8, 1.6, 1.4, 1.2, 1.0, 0.8])
    ax_h = ticks_axis(img, "y", 1967, 5, 400, 5, [24, 20, 18, 16, 14, 12, 10, 8], drop=())
    dark = mask_dark(img, 110)
    xc, yc, area = marker_centroids(restrict(dark, 1490, 1975, 16, 389), ax_xe.inv(cyc), open_px=5)
    Q = ax_Q(yc); h = ax_h(yc)
    # (f)
    ax_xf = ticks_axis(img, "x", 867, 1480, 2060, 4, [1, 2, 4, 5, 6, 7, 8, 9, 10.0], drop=(0,))
    ax_iL = ticks_axis(img, "y", 1499, 440, 880, -5, list(np.arange(100, -1, -10.0)))
    ax_d = ticks_axis(img, "y", 1980, 440, 880, 6, list(np.arange(100, 9, -10.0)), thr=200)
    r, g, b = chan(img)
    red = (r > 200) & (r - g > 45) & (r - b > 35)
    excl_f = [(1840, 480, 1975, 560)]          # '(f)' label
    xs_, ys_, a_ = marker_centroids(restrict(dark, 1486, 1996, 480, 866, exclude=excl_f), ax_xf.inv(cyc), open_px=3)
    xr_, yr_, ar_ = marker_centroids(restrict(red, 1486, 1996, 480, 866, exclude=excl_f), ax_xf.inv(cyc),
                                     open_px=3, fill=True, min_px=15, close_px=5)
    iL = ax_iL(ys_); dl = ax_d(yr_)
    eQ = (1.0 + ax_Q.resid_px) * ax_Q.per_px
    eh = (1.0 + ax_h.resid_px) * ax_h.per_px
    eI = (1.0 + ax_iL.resid_px) * ax_iL.per_px
    ed = (1.0 + ax_d.resid_px) * ax_d.per_px
    for k in range(10):
        print(f"  cycle {k+1:2d}: Q = {Q[k]:.3f} C/cm2, h = {h[k]:.1f} um, iL = {iL[k]:.1f} mA/cm2, delta = {dl[k]:.1f} um")
    write_csv("fig5ef_film_charge_iL_per_cycle.csv",
              ["figure: Fig. 5e (Q_film and uniform K3CrF6 film thickness vs cycle) and Fig. 5f (limiting current i_L and "
               "boundary-layer thickness vs cycle), paper p.7, figures/Figure 5.jpg, right column",
               "experiment: pure Cr, 10 CV cycles 0 -> 600 mV vs OCP at 10 mV/s, FLiNaK 600 C",
               "columns: cycle; Q_film_C_cm2 (C/cm^2, left axis of 5e); film_thickness_um (um, right axis of 5e, read from "
               "the SAME marker as Q: it is the authors' conversion, not an independent datum); iL_mA_cm2 (mA/cm^2, black "
               "squares in 5f); delta_bl_um (um, red open circles in 5f)",
               "method: marker centroid (largest blob after a binary opening that removes the dashed connectors) near each "
               "cycle tick",
               ax_xe.describe("5e x"), ax_Q.describe("5e left y (Q)"), ax_h.describe("5e right y (thickness)"),
               ax_xf.describe("5f x (tick at cycle 3 hidden by a marker)"), ax_iL.describe("5f left y (iL)"),
               ax_d.describe("5f right y (delta)"),
               f"uncertainty (1 px + tick residual): Q +/- {eQ:.3f} C/cm^2, thickness +/- {eh:.2f} um, iL +/- {eI:.2f} "
               f"mA/cm^2, delta +/- {ed:.2f} um",
               "text values (paper L403-404): iL 74.9 -> 16.5 mA/cm^2 and delta 16.3 -> 73.9 um (cycle 1 -> 10)",
               "notes: thickness uses Eq. 16 with rho(K3CrF6) = 2.66 g/cm3, M = 283.28 g/mol; it reproduces only with n = 1 "
               "(n = 2.5 would give ~9 um); delta from Eq. 17 with n = 2.5, D = 1e-5 cm2/s, C_sat = 5.06e-2 M"],
              ["cycle", "Q_film_C_cm2", "film_thickness_um", "iL_mA_cm2", "delta_bl_um"],
              [cyc, Q, h, iL, dl])
    overlay("fig5ef_markers.png", img, (1420, 0, 2070, 950),
            [(xc, yc, "r"), (xs_, ys_, "c"), (xr_, yr_, "b")], scale=2)
    return dict(Q=Q, h=h, iL=iL, delta=dl)


# --------------------------------------------------------------------------
# LSV families (SI Fig. S3a scan rates, Fig. 6 CrF3 additions)
# --------------------------------------------------------------------------

def trace_lsv(m, turns=3, gap=16, radius=3.0, step=2.0, forward=False):
    """Trace an E-log|i| LSV in a single-colour mask.

    Cathodic branch: from its most negative-E end (lowest, right-most pixel) towards OCP.
    Anodic branch (default): from its top end (highest E) back down to OCP, then reversed into
    sweep order.  ``forward=True``: from the left-most pixel (OCP, lowest |i|) rightward in sweep
    order, which follows narrow hairpins that the backward trace would short-cut.
    """
    ys, xs = np.nonzero(m)
    ymax = ys.max()
    low = ys >= ymax - 3
    kc = np.argmax(np.where(low, xs, -1))
    cat = march(m, (xs[kc], ys[kc]), (-1, -0.3), step=step, radius=radius, max_gap=gap, max_turns=1)
    if forward:
        k0 = np.argmin(xs)
        ano = march(m, (xs[k0], ys[k0]), (1, 0), step=step, radius=radius, max_gap=gap, max_turns=turns)
        return smooth_path(cat, 3), smooth_path(ano, 3)
    ka = np.argmin(ys)
    ano = march(m, (xs[ka], ys[ka]), (0, 1), step=step, radius=radius, max_gap=gap, max_turns=turns)
    return smooth_path(cat, 3), smooth_path(ano, 3)[::-1]


def lsv_family(img, ax_x, ax_y, masks, fname, header, check_name, check_box, turns=None, npts=200, radius=3.0,
               step=2.0, forward=(), gaps=None):
    rows, ser, feats = [], [], {}
    cols = ["k", "m", "c", "y", "g"]
    for j, (label, m) in enumerate(masks.items()):
        cat, ano = trace_lsv(m, turns=(turns or {}).get(label, 3), radius=radius, step=step,
                             forward=label in forward, gap=(gaps or {}).get(label, 16))
        Ec, ic = ax_y(cat[:, 1]), ax_x(cat[:, 0])
        Ea, ia = ax_y(ano[:, 1]), ax_x(ano[:, 0])
        ocp = float(np.median(np.concatenate([Ec[-8:], Ea[:8]])))
        feats[label] = dict(ocp=ocp, cat_end=(Ec[0], ic[0]), ano_end=(Ea[-1], ia[-1]), Ea=Ea, ia=ia, Ec=Ec, ic=ic)
        for k_, (sgn, p) in enumerate([(-1, cat), (1, ano)]):
            q = resample(p, npts)
            for e, ii in zip(ax_y(q[:, 1]), ax_x(q[:, 0])):
                rows.append((label, k_, e, ii, sgn * ii))
        ser += [(cat[:, 0], cat[:, 1], cols[j % 5]), (ano[:, 0], ano[:, 1], cols[j % 5])]
    OUT.mkdir(parents=True, exist_ok=True)
    return rows, ser, feats


def _write_family(fname, header, rows, labcol):
    with open(OUT / fname, "w") as f:
        f.write(f"# source: {CITATION}\n")
        for h in header:
            f.write(f"# {h}\n")
        f.write(f"{labcol},branch,E_V_K,i_abs_A_cm2,i_signed_A_cm2\n")
        for lab, br, e, ii, si in rows:
            f.write(f"{lab},{br},{e:.6g},{ii:.6g},{si:.6g}\n")
    print(f"  wrote {fname} ({len(rows)} rows)")


def _anodic_summary(f, Emax_peak=1.2):
    Ea, ia = f["Ea"], f["ia"]
    w = Ea < Emax_peak
    k = np.argmax(np.where(w, ia, -1))
    return Ea[k], ia[k]


def si_image3():
    print("SI image3 (Fig. S3: scan-rate series and Sand analysis)")
    img = load(SI / "image3.png")
    ax_x = ticks_axis(img, "x", 397, 70, 570, 5, [1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1, 10, 100], log=True)
    ax_y = ticks_axis(img, "y", 85, 5, 410, -5, list(np.round(np.arange(2.8, -0.01, -0.2), 2)))
    r, g, b = chan(img)
    excl = [(98, 83, 222, 172), (420, 35, 548, 56), (92, 224, 258, 246), (92, 306, 252, 328),
            (468, 282, 532, 312), (478, 344, 514, 370)]
    win = dict(x0=87, x1=553, y0=21, y1=360, exclude=excl)
    masks = {
        "0.5": drop_small(restrict((r > 200) & (r - g > 55) & (r - b > 55) & (np.abs(g - b) < 40), **win), 8),
        "1.0": drop_small(restrict((g > r + 20) & (b > g + 20) & (b > 120), **win), 8),
        "2.5": drop_small(restrict((g - r > 45) & (g - b > 45), **win), 8),
        "10": drop_small(restrict((r > g + 30) & (b > r + 25) & (b > 170), **win), 8),
    }
    rows, ser, feats = lsv_family(img, ax_x, ax_y, masks, None, None, None, None, turns={"10": 4})
    ex, ey = unc_line(ax_x, ax_y, 1.5)
    fs = []
    for lab, f in feats.items():
        Ea, ia = f["Ea"], f["ia"]
        up = Ea > 1.3
        fs.append(f"{lab} mV/s: OCP (end of cathodic trace) ~{f['Ec'][-1]:.3f} V; anodic trace starts at "
                  f"{Ea[0]:.3f} V/{ia[0]:.3g} A/cm2; anodic i range above 1.3 V: {ia[up].min():.3g}-{ia[up].max():.3g} "
                  f"A/cm2 (median {np.median(ia[up]):.3g}); cathodic end {f['cat_end'][0]:.3f} V/{f['cat_end'][1]:.3g} A/cm2; "
                  f"anodic end {f['ano_end'][0]:.3f} V/{f['ano_end'][1]:.3g} A/cm2")
        print("  " + fs[-1])
    _write_family("si_figS3a_lsv_scanrates.csv",
                  ["figure: SI Figure S3a, supplements/SI_images/image3.png, left panel",
                   "experiment: pure Cr, LSV at 0.5, 1.0, 2.5 and 10 mV/s, FLiNaK 600 C (after 1 h OCP)",
                   "columns: scan_rate_mV_s; branch (0 = cathodic, 1 = anodic); E_V_K (V vs pseudo K+/K); i_abs_A_cm2 "
                   "(|i|); i_signed_A_cm2 (negative on the cathodic branch)",
                   "row order: cathodic branch from its most negative E towards OCP, then anodic branch from OCP to the "
                   "end of the sweep (sweep order); 200 points per branch (arc length)",
                   "axes: x log10 |i|, y linear E",
                   ax_x.describe("x calibration"), ax_y.describe("y calibration"),
                   f"uncertainty: E +/- {ey*1000:.0f} mV, log10|i| +/- {ex:.3f} decade; the four curves overlap near OCP and "
                   "at 1.0-1.1 V, where occluded stretches (drawn under another colour) are bridged by straight segments",
                   "; ".join(fs),
                   "LIMITATION: between OCP and ~1.0-1.1 V the four anodic lines run within 2-3 px of each other (thin "
                   "lines, 0.021 V/px) and cannot be separated reliably; each anodic branch is given only from where the "
                   "tracer could follow it (see 'anodic trace starts at' above) to the end of the sweep. Use Fig. 4a "
                   "(fig4a_lsv_1mVs.csv) for the 1 mV/s CT region",
                   "notes: the SI text reports two saturation peaks at 1.1 and 1.65 V at 10 mV/s (the 10 mV/s loops at "
                   "~1.65 V and ~1.95 V are traced); low-resolution source (~0.021 V/px, ~0.015 decade/px)"],
                  rows, "scan_rate_mV_s")
    overlay("si_image3a_scanrates.png", img, (70, 10, 570, 410), ser, scale=2)

    # (b) iL (black open squares, left axis) and tau (red open circles, right axis) vs scan rate
    bx = ticks_axis(img, "x", 405, 725, 1210, 5, [-2, 0, 2, 4, 6, 8, 10.0], thr=170)
    biL = ticks_axis(img, "y", 734, 10, 415, -5, [0.45, 0.40, 0.35, 0.30, 0.25, 0.20, 0.15, 0.10, 0.05], thr=170)
    btau = ticks_axis(img, "y", 1203, 10, 415, 5, list(np.arange(5.5e4, -5.1e3, -5e3)), thr=230)
    nu = np.array([0.5, 1.0, 2.5, 10.0])
    dark = mask_dark(img, 110)
    red = (r > 200) & (r - g > 60) & (r - b > 60)
    xs_, ys_, _ = marker_centroids(restrict(dark, 737, 1200, 22, 403), bx.inv(nu), halfw=7, open_px=5, fill=True,
                                   close_px=3)
    xr_, yr_, _ = marker_centroids(restrict(red, 737, 1200, 22, 403), bx.inv(nu), halfw=7, open_px=5, fill=True,
                                   close_px=3)
    iL, tau = biL(ys_), btau(yr_)
    tau_lab = np.array([1377, 9211, 20207, 52441.0])
    for k in range(4):
        print(f"  S3b: {nu[k]:4.1f} mV/s: iL = {iL[k]:.3f} A/cm2; tau (marker) = {tau[k]:.0f} s (label {tau_lab[k]:.0f} s)")
    ei = (1.0 + biL.resid_px) * biL.per_px
    et = (1.0 + btau.resid_px) * btau.per_px
    write_csv("si_figS3b_iL_tau_vs_scanrate.csv",
              ["figure: SI Figure S3b, supplements/SI_images/image3.png, right panel",
               "columns: scan_rate_mV_s; iL_A_cm2 (black open squares, left axis; digitised); tau_s_marker (red circles, "
               "right axis; digitised); tau_s_label (value printed next to each circle in the figure)",
               bx.describe("x calibration"), biL.describe("left y (iL)"), btau.describe("right y (tau)"),
               f"uncertainty: iL +/- {ei:.4f} A/cm^2, tau +/- {et:.0f} s (1 px + tick residual)",
               "WARNING: the tau values are the authors' Sand-equation transition times; with their stated inputs "
               "(n = 2.5, D = 1e-5 cm2/s, C_sat = 5.06e-5 mol/cm3) i_L*sqrt(tau) should be ~0.034 A s^0.5/cm2, but these "
               "numbers give ~15 A s^0.5/cm2 (tau is ~1e5x too long; see MoltenFLiNaKSalt/analysis/chan2023_cr.md sec. 5). "
               "Do not use tau as model input"],
              ["scan_rate_mV_s", "iL_A_cm2", "tau_s_marker", "tau_s_label"], [nu, iL, tau, tau_lab])
    overlay("si_image3b_markers.png", img, (700, 0, 1260, 440), [(xs_, ys_, "c"), (xr_, yr_, "b")], scale=2)
    return feats


# --------------------------------------------------------------------------
# Fig. 6: LSV at 0.5 mV/s with 0, 0.14, 0.28, 1.00 wt% CrF3
# --------------------------------------------------------------------------

def fig6():
    print("Fig 6")
    img = load(FIG / "Figure 6.jpg")
    ax_x = ticks_axis(img, "x", 616, 110, 880, 7, [1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1, 10, 100], log=True)
    ax_y = ticks_axis(img, "y", 124, 5, 630, -6, list(np.round(np.arange(2.75, -0.01, -0.25), 2)))
    r, g, b = chan(img)
    s_ = img.max(axis=2) - img.min(axis=2)
    gg = img.mean(axis=2)
    excl = [(276, 70, 519, 222), (138, 222, 272, 278), (138, 418, 242, 472), (148, 518, 202, 562),
            (152, 326, 172, 384), (698, 310, 852, 342), (691, 358, 848, 392), (648, 398, 852, 488)]
    win = dict(x0=127, x1=865, y0=18, y1=600, exclude=excl)
    grey = (s_ < 35) & (gg < 185)                    # thin anodic 0 wt% line is light grey
    for yl in (328.5, 379.5, 502.5):                 # dash-dot Nernst lines (detected as right-frame ticks)
        grey[int(yl) - 2:int(yl) + 4, :] = False
    masks = {
        "0": drop_small(restrict(restrict(grey, **win), 200, 640, int(ax_y.inv(2.35)), int(ax_y.inv(0.46))), 8),
        "0.14": drop_small(restrict((r > 180) & (r - g > 60) & (r - b > 60), **win), 8),
        "0.28": drop_small(restrict((b > 150) & (b - r > 80) & (b - g > 30), **win), 8),
        "1.00": drop_small(restrict((g - r > 50) & (g - b > 20), **win), 8),
    }
    rows, ser, feats = lsv_family(img, ax_x, ax_y, masks, None, None, None, None, turns={k: 4 for k in masks},
                                  radius=2.2, step=1.5, gaps={"0": 30})
    ex, ey = unc_line(ax_x, ax_y, 1.5)
    ocp_tab = {"0": 0.977, "0.14": 1.103, "0.28": 1.341, "1.00": 1.412}
    fs = []
    for lab, f in feats.items():
        Ea, ia = f["Ea"], f["ia"]
        fs.append(f"{lab} wt%: OCP (end of cathodic trace) ~{f['Ec'][-1]:.3f} V (Table I {ocp_tab[lab]:.3f}); anodic trace "
                  f"starts at {Ea[0]:.3f} V/{ia[0]:.3g}; cathodic end {f['cat_end'][0]:.3f} V/{f['cat_end'][1]:.3g} A/cm2; "
                  f"anodic end {f['ano_end'][0]:.3f} V/{f['ano_end'][1]:.3g} A/cm2; anodic median i above OCP+0.3 V "
                  f"{np.median(ia[Ea > f['Ec'][-1] + 0.3]):.3g} A/cm2")
        print("  " + fs[-1])
    _write_family("fig6_lsv_crf3_additions.csv",
                  ["figure: Fig. 6 (paper p.7), figures/Figure 6.jpg",
                   "experiment: pure Cr, LSV at 0.5 mV/s in FLiNaK with 0, 0.14, 0.28 and 1.00 wt% CrF3 added, 600 C",
                   "columns: crf3_wt_pct; branch (0 = cathodic, 1 = anodic); E_V_K (V vs pseudo K+/K); i_abs_A_cm2 (|i|); "
                   "i_signed_A_cm2 (negative on the cathodic branch)",
                   "row order: cathodic branch from its most negative E towards OCP, then anodic branch from OCP to the end "
                   "of the sweep; 200 points per branch (arc length)",
                   "axes: x log10 |i|, y linear E",
                   ax_x.describe("x calibration"), ax_y.describe("y calibration"),
                   f"uncertainty: E +/- {ey*1000:.0f} mV, log10|i| +/- {ex:.3f} decade; noisy anodic plateaus are traced "
                   "through their centre line",
                   "; ".join(fs),
                   "notes: 0 wt% trace is dark grey like the dash-dot Nernst lines; rows within 2-3 px of those lines "
                   "(1.26, 1.02, 0.44 V) were blanked and bridged; near OCP the 0 wt% trace is a dense multi-line wedge "
                   "(noise), traced through its centre; 1 wt% CrF3 (~0.18 M) exceeds the 0.3 wt% solubility (possibly "
                   "two-phase); the narrow 0.14 wt% hairpin at 1.10-1.14 V (loop reaching ~0.045 A/cm2) is short-cut by the tracer "
                   "(its two lines are <4 px apart); concentrations: see table_S1_reaction_order.csv for the ~10x Table S1 vs Fig. S4 issue"],
                  rows, "crf3_wt_pct")
    overlay("fig6_lsv_crf3.png", img, (110, 0, 880, 630), ser, scale=2)
    return feats


# --------------------------------------------------------------------------
# Figs 14-15: simulated Evans diagrams (authors' model curves)
# --------------------------------------------------------------------------

E_K_OFFSET = 4.681   # E(V vs K+/K) = E(V vs F2/F-) + 4.681 (paper L217-218)


def _evans_axes(img, frame):
    x0, x1, y0, y1 = frame
    ax_x = ticks_axis(img, "x", y1, x0 - 10, x1 + 10, 7, [1e-4, 1e-3, 1e-2, 0.1, 1, 10], log=True)
    ax_y = ticks_axis(img, "y", x0, y0 - 10, y1 + 10, -8, list(np.arange(-2.0, -6.01, -0.5)))
    return ax_x, ax_y


def _edge_runs(mask, col, minw=1):
    return [c for c, w in _runs(mask[:, col]) if w >= minw]


def _left_starts(mask, x0, width=25, sep=8):
    """Start points of curves entering at the left frame: row clusters of mask pixels in [x0, x0+width)."""
    ys, xs = np.nonzero(mask[:, x0:x0 + width])
    if len(ys) == 0:
        return []
    o = np.argsort(ys)
    ys, xs = ys[o], xs[o]
    groups, cur = [], [0]
    for k in range(1, len(ys)):
        if ys[k] - ys[k - 1] > sep:
            groups.append(cur); cur = []
        cur.append(k)
    groups.append(cur)
    out = []
    for gidx in groups:
        j = gidx[np.argmin(xs[gidx])]
        out.append((xs[j] + x0, ys[j]))
    return out


def _trace_from(mask, start, direction, gap=16, turns=0, radius=3.0, step=2.0):
    p = march(mask, start, direction, step=step, radius=radius, max_gap=gap, max_turns=turns)
    return smooth_path(p, 3)


def _evans_write(fname, header, curves, axes, npts=200):
    rows = []
    for (panel, label), p in curves.items():
        ax_x, ax_y = axes[panel]
        q = resample(p, npts)
        for e, ii in zip(ax_y(q[:, 1]), ax_x(q[:, 0])):
            rows.append((panel, label, e, e + E_K_OFFSET, ii))
    with open(OUT / fname, "w") as f:
        f.write(f"# source: {CITATION}\n")
        for h in header:
            f.write(f"# {h}\n")
        f.write("panel,curve,E_V_F2F,E_V_K,i_A_cm2\n")
        for r_ in rows:
            f.write(f"{r_[0]},{r_[1]},{r_[2]:.6g},{r_[3]:.6g},{r_[4]:.6g}\n")
    print(f"  wrote {fname} ({len(rows)} rows)")


def _limiting(p, ax_x, ax_y, Elo=-5.8, Ehi=-5.2):
    E, i = ax_y(p[:, 1]), ax_x(p[:, 0])
    w = (E > Elo) & (E < Ehi)
    return np.median(i[w]) if w.any() else np.nan


def fig14():
    print("Fig 14")
    img = load(FIG / "Figure 14.jpg")
    r, g, b = chan(img)
    red = (r > 190) & (g < 110) & (b < 110)
    blue = (b > 120) & (b - r > 60) & (b - g > 25)
    orange = (r > 200) & (g > 110) & (g < 200) & (b < 120) & (r - b > 110)
    curves, feats, ser = {}, [], []
    # ---- (a)
    fa = (136, 897, 21, 637)
    ax_x, ax_y = _evans_axes(img, fa)
    excl_a = [(305, 548, 430, 620), (470, 548, 585, 625), (598, 548, 725, 625), (760, 495, 885, 615),
              (300, 55, 520, 170), (560, 110, 860, 185), (560, 270, 860, 340), (140, 30, 230, 90),
              (556, 25, 582, 355)]                     # text boxes and the red MT/CT braces
    win = dict(x0=fa[0] + 2, x1=fa[1] - 1, y0=fa[2] + 2, y1=fa[3] - 1, exclude=excl_a)
    mb = drop_small(restrict(blue, **win), 6)
    mr = drop_small(restrict(red, **win), 6)
    starts = _left_starts(mb, fa[0] + 2)            # top -> bottom: 1000, 100, 10 ppm
    labs = ["HF_1000ppm", "HF_100ppm_dashed", "HF_10ppm"]
    if len(starts) != 3:
        raise RuntimeError(f"Fig 14a: expected 3 blue curves at the left edge, found {starts}")
    for lab, st in zip(labs, starts):
        curves[("a", lab)] = _trace_from(mb, st, (1, 0.3), gap=32 if "dash" in lab else 18)
    curves[("a", "Cr_anodic_1e-3M")] = _trace_from(mr, _left_starts(mr, fa[0] + 2)[0], (1, -0.1), gap=18)
    ax_a = (ax_x, ax_y)
    # ---- (b)
    fb = (1194, 1953, 21, 633)
    bx, by = _evans_axes(img, fb)
    excl_b = [(1300, 45, 1578, 160), (1620, 165, 1908, 272), (1510, 485, 1715, 575), (1205, 480, 1440, 625),
              (1740, 55, 1945, 145), (1200, 28, 1270, 90)]
    # orange call-out arrowheads (their shafts are too faint for the mask), located as separate blobs
    excl_b += [(1417, 207, 1427, 224), (1708, 323, 1724, 336), (1498, 443, 1514, 454)]
    mo = drop_small(restrict(orange, x0=fb[0] + 2, x1=fb[1] - 1, y0=fb[2] + 2, y1=fb[3] - 1, exclude=excl_b), 6)
    mrb = drop_small(restrict(red, x0=fb[0] + 2, x1=fb[1] - 1, y0=fb[2] + 2, y1=fb[3] - 1, exclude=excl_b), 6)
    starts = _left_starts(mo, fb[0] + 2)            # top -> bottom: salt film, bulk saturated, unpurified
    if len(starts) != 3:
        raise RuntimeError(f"Fig 14b: expected 3 orange curves at the left edge, found {starts}")
    labs_b = ["CrIII_CrII_saltfilm_shortdash", "CrIII_CrII_bulksat_longdash", "CrIII_CrII_unpurified_solid"]
    for lab, st in zip(labs_b, starts):
        curves[("b", lab)] = _trace_from(mo, st, (1, 0.3), gap=32 if "dash" in lab else 18)
    curves[("b", "Cr_anodic_1e-3M")] = _trace_from(mrb, _left_starts(mrb, fb[0] + 2)[0], (1, -0.1), gap=18)
    # features
    for (pan, lab), p in curves.items():
        axx, axy = (ax_x, ax_y) if pan == "a" else (bx, by)
        E, ii = axy(p[:, 1]), axx(p[:, 0])
        if lab.startswith("Cr_anodic"):
            w = E > -3.0
            feats.append(f"({pan}) {lab}: E(1e-4 A/cm2) = {np.interp(-4, np.log10(ii), E):.3f} V_F2F, "
                         f"vertical (MT) at i = {np.median(ii[w]):.4g} A/cm2")
        else:
            feats.append(f"({pan}) {lab}: E at left edge (1e-4) = {E[0]:.3f} V_F2F, iL (median, -5.8..-5.2 V) = "
                         f"{_limiting(p, axx, axy):.4g} A/cm2")
        print("  " + feats[-1])
        ser.append((p[:, 0], p[:, 1], "k"))
    ex, ey = unc_line(ax_x, ax_y, 1.5)
    _evans_write("fig14_evans_model.csv",
                 ["figure: Fig. 14 (paper p.12), figures/Figure 14.jpg; SIMULATED Evans diagrams (authors' model, Table II "
                  "parameters), not measurements",
                  "panel a: anodic Cr/Cr(II)/Cr(III) at [ions] = 1e-3 M (red) and cathodic HF/H2 at 10, 100 (dashed), 1000 ppm (blue)",
                  "panel b: the same anodic curve and cathodic Cr(III)/Cr(II): unpurified (1e-3/1e-3 M, solid), bulk saturated "
                  "(Cr(II) 4.40e-3, Cr(III) 5.06e-2 M, long dash), salt film (Cr(II) 1e-6, Cr(III) 5.06e-2 M, short dash); "
                  "curves identified by their start potential vs the Table II Nernst values (-3.668, -3.484, -2.853 V_F2F)",
                  "columns: panel; curve; E_V_F2F (V vs F2/F-, left axis); E_V_K = E_V_F2F + 4.681 (paper's conversion; the "
                  "right axis of the figure agrees to ~1 mV); i_A_cm2 (|i|, A/cm^2)",
                  "200 points per curve, arc length; each curve ordered from the left edge (i = 1e-4) to its far end",
                  ax_x.describe("x calibration (a)"), ax_y.describe("y calibration (a)"),
                  bx.describe("x calibration (b)"), by.describe("y calibration (b)"),
                  f"uncertainty: E +/- {ey*1000:.0f} mV, log10 i +/- {ex:.3f} decade; dashed curves bridged across dash gaps",
                  "; ".join(feats),
                  "notes: the cathodic Cr(III)/Cr(II) limiting currents plotted in (b) are ~10x the Table II i_L values "
                  "(9.65e-4 and 4.88e-2 A/cm2); the HF limiting currents in (a) agree with Table II (see table_II_evans_parameters.csv)"],
                 curves, {"a": (ax_x, ax_y), "b": (bx, by)})
    overlay("fig14_evans.png", img, (100, 0, 2000, 700), ser, scale=1)
    return feats


def fig15():
    print("Fig 15")
    img = load(FIG / "Figure 15.jpg")
    r, g, b = chan(img)
    red = (r > 190) & (g < 110) & (b < 110)
    blue = (b > 150) & (b - r > 80) & (b - g > 30)
    black = (img.mean(axis=2) < 70) & ((img.max(axis=2) - img.min(axis=2)) < 40)
    panels = {
        "a": ((130, 902, 22, 644), [(155, 129, 502, 238), (533, 331, 864, 435), (424, 409, 476, 460),
                                    (155, 57, 207, 98)], "HF_10ppm"),
        "b": ((1177, 1950, 17, 639), [(1180, 17, 1568, 114), (1604, 207, 1925, 326), (1356, 414, 1408, 461),
                                     (1195, 20, 1250, 70)], "HF_1000ppm"),
    }
    curves, axes, feats, ser = {}, {}, [], []
    for pan, (fr, excl, hf) in panels.items():
        ax_x, ax_y = _evans_axes(img, fr)
        axes[pan] = (ax_x, ax_y)
        win = dict(x0=fr[0] + 2, x1=fr[1] - 1, y0=fr[2] + 2, y1=fr[3] - 1, exclude=excl)
        mr = drop_small(restrict(red, **win), 6)
        mb = drop_small(restrict(blue, **win), 6)
        mk = drop_small(restrict(black, **win), 14)     # drops the dotted beta_a triangle and small text
        curves[(pan, hf)] = _trace_from(mb, _left_starts(mb, fr[0] + 2)[0], (1, 0.3), gap=24)
        curves[(pan, "Cr_anodic")] = _trace_from(mr, _left_starts(mr, fr[0] + 2)[0], (1, -0.1), gap=34, turns=2)
        # combined curve: distinct from red/blue only near E_corr, left of the red/blue intersection
        pr, pb = curves[(pan, "Cr_anodic")], curves[(pan, hf)]
        xg = np.arange(fr[0] + 3, fr[1] - 3)

        def y_at(p):
            o = np.argsort(p[:, 0])
            return np.interp(xg, p[o, 0], p[o, 1], left=np.nan, right=np.nan)
        yr_, yb_ = y_at(pr[ax_y(pr[:, 1]) < -3.8]), y_at(pb)
        kx = int(np.nanargmin(np.abs(yr_ - yb_)))
        x_int, y_int = xg[kx], 0.5 * (yr_[kx] + yb_[kx])
        if ax_y(pr[:, 1]).max() < -3.0:
            # red MT vertical hidden under the black dashes (which coincide with it right of E_corr): retrace
            mr2 = mr.copy()
            yv, xv = int(y_int) - 4, int(x_int) + 4
            mr2[:yv, xv:] |= mk[:yv, xv:]
            pr = _trace_from(mr2, _left_starts(mr, fr[0] + 2)[0], (1, -0.1), gap=34, turns=2)
            curves[(pan, "Cr_anodic")] = pr
        pts = []
        for x in range(fr[0] + 3, int(x_int) - 2):
            pts += [(x, c) for c, w in _runs(mk[:, x]) if abs(c - y_int) < 12]
        pts = np.array(pts, float)
        # the two net branches run parallel a few px apart (or on top of each other): split about a robust line
        left = pts[:, 0] < np.percentile(pts[:, 0], 70)
        ka, kb_ = np.polyfit(pts[left, 0], pts[left, 1], 1)
        res = pts[:, 1] - (ka * pts[:, 0] + kb_)
        up = pts[res <= 1.5]
        lo = pts[res >= -1.5]
        curves[(pan, "combined_upper_near_Ecorr")] = up[np.argsort(up[:, 0])]
        curves[(pan, "combined_lower_near_Ecorr")] = lo[np.argsort(lo[:, 0])]
        up, lo = up[np.argsort(up[:, 0])], lo[np.argsort(lo[:, 0])]
        feats.append(f"({pan}) red/blue intersection (mixed potential) at {ax_y(y_int):.3f} V_F2F, "
                     f"{ax_x(x_int):.3g} A/cm2; combined dashed curve, median over the leftmost 30 px: upper branch "
                     f"{ax_y(np.median(up[up[:, 0] < fr[0] + 33, 1])):.3f}, lower branch "
                     f"{ax_y(np.median(lo[lo[:, 0] < fr[0] + 33, 1])):.3f} V_F2F")
        pa = curves[(pan, "Cr_anodic")]; pc = curves[(pan, hf)]
        feats.append(f"({pan}) anodic vertical at {np.median(ax_x(pa[ax_y(pa[:, 1]) > -3.0, 0])):.4g} A/cm2; "
                     f"{hf} iL = {_limiting(pc, ax_x, ax_y):.4g} A/cm2")
        for p in [curves[k] for k in curves if k[0] == pan]:
            ser.append((p[:, 0], p[:, 1], "k"))
    for f_ in feats:
        print("  " + f_)
    ax_x, ax_y = axes["a"]
    ex, ey = unc_line(ax_x, ax_y, 1.5)
    _evans_write("fig15_evans_tafel_validity.csv",
                 ["figure: Fig. 15 (paper p.13), figures/Figure 15.jpg; SIMULATED Evans diagrams (authors' model)",
                  "panel a: Cr/Cr(II)/Cr(III) anodic (red), HF/H2 at 10 ppm (blue), combined net curve (black dashed); "
                  "panel b: same with HF at 1000 ppm",
                  "columns: panel; curve; E_V_F2F (V vs F2/F-); E_V_K = E_V_F2F + 4.681; i_A_cm2 (|i|, A/cm^2)",
                  "combined (net) curve: only the part that differs from the red and blue curves is digitised, i.e. the two "
                  "dashed branches between the left edge and the red/blue intersection (upper = net anodic, lower = net "
                  "cathodic); elsewhere it lies on the red curve (above E_corr) or the blue curve (below); 200 points per curve",
                  ax_x.describe("x calibration (a)"), ax_y.describe("y calibration (a)"),
                  axes["b"][0].describe("x calibration (b)"), axes["b"][1].describe("y calibration (b)"),
                  f"uncertainty: E +/- {ey*1000:.0f} mV, log10 i +/- {ex:.3f} decade; red/blue lie partly under the black "
                  "dashes (bridged)",
                  "; ".join(feats),
                  "notes: the caption of Fig. 15a says HF at 100 ppm but the legend says 10 ppm; the legend is used here"],
                 curves, axes)
    overlay("fig15_evans.png", img, (100, 0, 2000, 700), ser, scale=1)
    return feats


# --------------------------------------------------------------------------
# Tables (transcribed from paper.txt / SI.txt / rendered PDF page 13) and Fig. S4 marker positions
# --------------------------------------------------------------------------

def _write_rows(name, header, cols, rows):
    with open(OUT / name, "w") as f:
        f.write(f"# source: {CITATION}\n")
        for h in header:
            f.write(f"# {h}\n")
        f.write(",".join(cols) + "\n")
        for r_ in rows:
            f.write(",".join("" if v is None else str(v) for v in r_) + "\n")
    print(f"  wrote {name} ({len(rows)} rows)")


def tables():
    print("Tables I, II, S1 and Fig. S4 marker positions")
    # ---- Table I (paper p.7; paper.txt L414-424)
    _write_rows(
        "table_I_kinetics.csv",
        ["table: Table I, paper p.7 (paper.txt L414-424): kinetic parameters from graphical analysis of LSV "
         "(0.5 mV/s; see Fig. 6) of Cr in FLiNaK at 600 C with CrF3 additions",
         "columns: crf3_wt_pct; OCP_V_K (V vs pseudo K+/K); OCP_V_F2F (V vs F2/F-); beta_a_mV_dec; beta_c_mV_dec; "
         "i0a_mA_cm2; i0c_mA_cm2; alpha_a (-); n_e (mol e- per mol Cr)",
         "transcribed verbatim, not corrected. beta_a is after iR, cathodic-current and limiting-current corrections "
         "(SI Fig. S2; Eqs 1-3). i0a/i0c are Tafel extrapolations to OCP (corrosion-current-like mixed-potential "
         "quantities), not exchange currents of a single couple",
         "known inconsistencies (flagged, not corrected): text gives beta_a = 54.3 mV/dec for 0 wt% (L327) and "
         "beta_c = -597 mV/dec for 0.28 wt% (L475); alpha_a = 2.303RT/(n F beta_a) with T = 873.15 K reproduces "
         "1.34, 1.30, 1.05, 1.16 instead of 1.38, 1.31, 0.934, 1.174; the text OCP for 0 wt% is +0.92 V (L284). "
         "The red dashed anodic Tafel line drawn in Fig. 4a has a slope of ~124 mV/dec (see fig4a_lsv_1mVs.csv)"],
        ["crf3_wt_pct", "OCP_V_K", "OCP_V_F2F", "beta_a_mV_dec", "beta_c_mV_dec", "i0a_mA_cm2", "i0c_mA_cm2",
         "alpha_a", "n_e"],
        [(0, 0.977, -3.704, 54.2, -974, 0.304, 0.110, 1.38, 2.39),
         (0.14, 1.103, -3.578, 57.3, -676, 0.468, 0.176, 1.31, 2.33),
         (0.28, 1.341, -3.340, 67.2, -425, 0.197, 0.147, 0.934, 2.46),
         (1.00, 1.412, -3.269, 64.1, -321, 0.431, 0.060, 1.174, 2.33)])
    # ---- Table II (paper p.13; verified against a 250 dpi render of the PDF page because the text extraction
    #      loses the merged i0 cell)
    _write_rows(
        "table_II_evans_parameters.csv",
        ["table: Table II, paper p.13: parameters used for the Evans diagrams (Figs 14-15). CrF3- = Cr(II), CrF6(3-) = Cr(III)",
         "columns: reaction; conc_CrF3m_M; conc_CrF6_M; conc_HF_M_as_printed; conc_HF_ppm_as_printed; E_Nernst_V_F2F; "
         "E_Nernst_V_K (= E_V_F2F + 4.681, derived); i0_A_cm2; iL_A_cm2",
         "footnote: [F-] = 49.3 M (stoichiometric); D(HF) = D(CrF6 3-) = 1e-5 cm2/s (assumed); boundary layer 10 um for "
         "all reactions",
         "i0 = 1e-4 A/cm2 is printed once in a merged cell spanning the whole i0 column (render of p.13); the Cr/Cr(II) "
         "row therefore also has 1e-4 by that reading. iL 4.88e-2 is one merged cell shared by the 'bulk saturated' "
         "and 'salt film' Cr(III)/Cr(II) rows",
         "FLAG (not corrected): the HF molarity labels are scrambled as printed: '5e-4 M or 10 ppm', '5e-2 M or 100 ppm', "
         "'5e-3 M or 1000 ppm'. The iL column (9.65e-4, 9.65e-3, 9.65e-2 A/cm2 = F*D*c/delta with c = 1e-3, 1e-2, 1e-1 M) "
         "and the 173 mV/decade Nernst steps correspond to 10x steps in concentration, i.e. 10/100/1000 ppm ~ 1e-3/1e-2/"
         "1e-1 M",
         "FLAG: the cathodic Cr(III)/Cr(II) limiting currents drawn in Fig. 14b (~1e-2 and ~0.49 A/cm2, "
         "fig14_evans_model.csv) are ~10x the iL printed here (9.65e-4, 4.88e-2); the HF values in Fig. 14a match"],
        ["reaction", "conc_CrF3m_M", "conc_CrF6_M", "conc_HF_M_as_printed", "conc_HF_ppm_as_printed",
         "E_Nernst_V_F2F", "E_Nernst_V_K", "i0_A_cm2", "iL_A_cm2"],
        [("Cr(s) + 3F- <-> CrF3- + 2e-", 1e-3, None, None, None, -4.254, round(-4.254 + E_K_OFFSET, 3), 1e-4, 4.79e-2),
         ("CrF3- + 3F- <-> CrF6(3-) + e- [unpurified]", 1e-3, 1e-3, None, None, -3.668, round(-3.668 + E_K_OFFSET, 3),
          1e-4, 9.65e-4),
         ("CrF3- + 3F- <-> CrF6(3-) + e- [bulk saturated]", 4.40e-3, 5.06e-2, None, None, -3.484,
          round(-3.484 + E_K_OFFSET, 3), 1e-4, 4.88e-2),
         ("CrF3- + 3F- <-> CrF6(3-) + e- [salt film]", 1e-6, 5.06e-2, None, None, -2.853, round(-2.853 + E_K_OFFSET, 3),
          1e-4, 4.88e-2),
         ("HF + e- <-> 1/2 H2 + F-", None, None, 5e-4, 10, -3.452, round(-3.452 + E_K_OFFSET, 3), 1e-4, 9.65e-4),
         ("HF + e- <-> 1/2 H2 + F-", None, None, 5e-2, 100, -3.279, round(-3.279 + E_K_OFFSET, 3), 1e-4, 9.65e-3),
         ("HF + e- <-> 1/2 H2 + F-", None, None, 5e-3, 1000, -3.106, round(-3.106 + E_K_OFFSET, 3), 1e-4, 9.65e-2)])
    # ---- SI Table S1 (SI.txt L25-82) + Fig. S4 marker positions
    img = load(SI / "image4.png")
    ax_x = ticks_axis(img, "x", 540, 100, 770, 7, [1e-3, 1e-2, 1e-1, 1.0], log=True)
    ax_y = ticks_axis(img, "y", 118, 15, 550, -7, [1.0, 0.1, 0.01], log=True)
    s_ = img.max(axis=2) - img.min(axis=2)
    m = restrict(s_ > 100, 121, 754, 28, 537, exclude=[(125, 40, 330, 240), (380, 400, 625, 470)])
    clusters = [(c, w) for c, w in _runs(m.sum(axis=0) > 0) if w >= 15]
    conc_plot, imin, imax = [], [], []
    for c, w in clusters:
        a, b = int(c - w / 2), int(c + w / 2) + 1
        ys = np.nonzero(m[:, a:b].any(axis=1))[0]
        conc_plot.append(ax_x(c))
        imax.append(ax_y(ys.min() + 6))     # marker half-height ~6 px
        imin.append(ax_y(ys.max() - 6))
    if len(conc_plot) != 4:
        raise RuntimeError(f"Fig. S4: expected 4 marker clusters, found {clusters}")
    print("  Fig. S4 plotted concentrations (M): " + ", ".join(f"{v:.3g}" for v in conc_plot))
    s1 = [(0, 1.0e-3, [1.3e-2, 1.3e-2, 1.3e-2, 1.4e-2, 1.4e-2, 1.5e-2]),
          (0.14, 2.1e-3, [3.5e-2, 3.7e-2, 4.0e-2, 4.6e-2, 4.8e-2, 6.6e-2]),
          (0.28, 4.3e-3, [8.4e-2, 8.4e-2, 9.0e-2, 9.7e-2, 1.1e-1, 1.2e-1]),
          (1.00, 1.5e-2, [1.1e-1, 1.2e-1, 1.3e-1, 1.4e-1, 1.4e-1, 1.8e-1])]
    rows = []
    for k, (wt, c, ii) in enumerate(s1):
        rows.append((wt, c, f"{conc_plot[k]:.3g}", *ii, f"{imin[k]:.3g}", f"{imax[k]:.3g}"))
    _write_rows(
        "table_S1_reaction_order.csv",
        ["table: SI Table S1 (SI.txt L25-82): 'true anodic current density' of Cr at 1-10 mV vs E_oc for CrF3 additions, "
         "FLiNaK 600 C; used for the reaction-order plot SI Fig. S4 (supplements/SI_images/image4.png)",
         "columns: crf3_wt_pct; conc_CrF3_M_tableS1 (as printed); conc_CrF3_M_figS4_plotted (x of the marker cluster in "
         "Fig. S4, digitised: log axis, " + ax_x.describe("x").split(": ", 1)[1] + "); i_1mV..i_10mV_A_cm2 (as printed); "
         "figS4_i_min/max_A_cm2 (range of marker centres in that cluster, digitised, +/- ~0.03 decade)",
         "regression printed in Table S1 (i vs [CrF3] slope = reaction order): slope 0.435, 0.446, 0.453, 0.460, 0.487, "
         "0.488 and R2 0.942, 0.947, 0.962, 0.964, 0.988, 0.989 for 1, 2, 3, 4, 5, 10 mV",
         "FLAG (not corrected): the concentrations printed in Table S1 (1.0e-3, 2.1e-3, 4.3e-3, 1.5e-2 M) are ~10x lower "
         "than the x positions at which the same points are plotted in Fig. S4 (~1e-3, 0.027, 0.053, 0.18 M); the plotted "
         "values match the wt% -> molarity conversion (0.14 wt% ~ 0.026 M at ~2.0 g/cm3). A log-log fit of the printed "
         "1 mV and 10 mV currents gives slopes 0.42 and 0.49 against the plotted concentrations (printed: 0.435, 0.488) "
         "but 0.78 and 0.86 against the printed concentrations, so the printed concentration column is the likely error",
         "FLAG: the 0 wt% currents (13-15 mA/cm2 at 1-10 mV) are ~20-100x larger than Fig. 5c (0.1-0.7 mA/cm2 at "
         "1-10 mV vs OCP, 10 mV/s CV) and than i0a = 0.304 mA/cm2 in Table I",
         "the SI text calls the plot 'Figure S3' in places; the image is the one captioned Figure S4"],
        ["crf3_wt_pct", "conc_CrF3_M_tableS1", "conc_CrF3_M_figS4_plotted", "i_1mV_A_cm2", "i_2mV_A_cm2",
         "i_3mV_A_cm2", "i_4mV_A_cm2", "i_5mV_A_cm2", "i_10mV_A_cm2", "figS4_i_min_A_cm2", "figS4_i_max_A_cm2"],
        rows)
    overlay("si_image4_clusters.png", img, (100, 0, 790, 560),
            [([c for c, w in clusters], [ax_y.inv(v) for v in imax], "c"),
             ([c for c, w in clusters], [ax_y.inv(v) for v in imin], "b")], scale=1)
    return conc_plot

PANELS = {
    "fig4a": fig4a, "fig4bc": fig4bc, "si_image6": si_image6, "si_image5": si_image5, "fig7a": fig7a,
    "fig7b": fig7b, "fig5d": fig5d, "fig5ef": fig5ef, "si_image3": si_image3, "fig6": fig6, "fig14": fig14,
    "fig15": fig15, "tables": tables,
}


def main(argv):
    """Run the named panels (default: all).  Each writes its CSV(s) and a check/ overlay."""
    names = argv or list(PANELS)
    for n in names:
        PANELS[n]()


if __name__ == "__main__":
    main(sys.argv[1:])
