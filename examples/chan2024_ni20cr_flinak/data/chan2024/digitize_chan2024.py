#!/usr/bin/env python
"""Digitise Chan et al., J. Electrochem. Soc. 171, 081501 (2024) into CSVs.

Ni20Cr (wt%) dealloying in molten FLiNaK at 600 C. The script reads the local,
copyrighted source images (gitignored, never copied here) and writes:

* one CSV per digitised curve or transcribed table in this folder;
* overlay PNGs in ``check/`` (gitignored: they contain publisher pixels) that
  re-plot the digitised points on top of the source crop.

Run from anywhere:

    .venv-gb10/bin/python examples/chan2024_ni20cr_flinak/data/chan2024/digitize_chan2024.py

Method (all panels): the plot frame and the tick marks are located from dark
pixel runs; each axis map (linear or log10) is a least-squares line through
>= 5 tick centres, and its RMS residual is reported. Curves are extracted by
colour masks (blue/red/yellow) or by dark-pixel tracing with continuity
tracking (black/grey curves). Pixel positions are converted to data units only
through the fitted tick maps. Values are never typed in by hand, except the
table transcriptions (Tables I-III, S1-S6), which are copied from the paper
text and checked against the page images.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
SRC_REL = Path("MoltenFLiNaKSalt/papers/chan2024_morphological")
SRC = REPO / SRC_REL
CHECK = HERE / "check"

PAPER = "Chan et al., J. Electrochem. Soc. 171, 081501 (2024), doi:10.1149/1945-7111/ad6037"
AREA_NOTE = (
    "current/charge are per cm^2 as plotted by the authors; the electrode area used for "
    "normalisation is not stated in the paper (see PROVENANCE.md)"
)
IR_NOTE = "no iR correction applied (as measured by the authors, R_s ~0.5-0.9 ohm cm^2 from Tables S3-S5)"


# ----------------------------------------------------------------------------
# image helpers
# ----------------------------------------------------------------------------
def load(rel: str) -> np.ndarray:
    return np.asarray(Image.open(SRC / rel).convert("RGB")).astype(np.int32)


def gray(im: np.ndarray) -> np.ndarray:
    return im.mean(axis=2)


def runs_1d(flags: np.ndarray) -> list[tuple[int, int]]:
    """Return (start, end_inclusive) of True runs."""
    out, i, n = [], 0, len(flags)
    while i < n:
        if flags[i]:
            j = i
            while j < n and flags[j]:
                j += 1
            out.append((i, j - 1))
            i = j
        else:
            i += 1
    return out


def tick_centres(g: np.ndarray, axis: str, band: tuple[int, int], lo: int, hi: int, thr: float = 110,
                 frac: float = 0.6, mode: str = "frac") -> np.ndarray:
    """Centres of dark runs in a thin strip parallel to an axis.

    axis='x': strip = rows band[0]:band[1], scanned over columns lo:hi.
    axis='y': strip = cols band[0]:band[1], scanned over rows lo:hi.
    """
    strip = g[band[0] : band[1], lo:hi] if axis == "x" else g[lo:hi, band[0] : band[1]].T
    if mode == "min":  # thin (1 px) ticks: darkest pixel across the strip
        prof = (strip.min(axis=0) < thr).astype(float)
    else:
        prof = (strip < thr).mean(axis=0)
    return np.array([(a + b) / 2 + lo for a, b in runs_1d(prof >= frac)])


def snap(approx: list[float], centres: np.ndarray, tol: float = 6.0) -> np.ndarray:
    out = []
    for a in approx:
        k = np.argmin(np.abs(centres - a))
        if abs(centres[k] - a) > tol:
            raise RuntimeError(f"no tick near {a} (closest {centres[k]})")
        out.append(centres[k])
    return np.array(out)


@dataclass
class Axis:
    pix: np.ndarray
    vals: np.ndarray
    log: bool
    name: str = ""

    def __post_init__(self):
        v = np.log10(self.vals) if self.log else self.vals
        self.a, self.b = np.polyfit(self.pix, v, 1)  # v = a*pix + b
        self.resid_data = v - (self.a * self.pix + self.b)
        self.resid_px = self.resid_data / self.a
        self.rms_px = float(np.sqrt(np.mean(self.resid_px**2)))

    def to_data(self, p):
        v = self.a * np.asarray(p, float) + self.b
        return 10**v if self.log else v

    def to_pix(self, d):
        v = np.log10(d) if self.log else np.asarray(d, float)
        return (v - self.b) / self.a

    def per_px(self) -> float:
        """Data units (decades if log) per pixel."""
        return abs(self.a)

    def describe(self) -> str:
        unit = "decade" if self.log else "unit"
        ticks = ", ".join(f"{v:g}@{p:.1f}px" for v, p in zip(self.vals, self.pix))
        return (
            f"{self.name} {'log10' if self.log else 'linear'} fit through ticks [{ticks}]; "
            f"RMS residual {self.rms_px:.2f} px; scale {abs(self.a):.3g} {unit}/px"
        )


def sigma_data(ax: Axis, line_px: float) -> float:
    """1-sigma digitisation error in axis units (decades if log).

    Combines tick-fit RMS residual and half the drawn line thickness (the curve
    centre is uncertain by about half its width) in quadrature, plus 0.5 px
    pixel quantisation.
    """
    px = np.sqrt(ax.rms_px**2 + (line_px / 2) ** 2 + 0.5**2)
    return float(px * ax.per_px())


# ---------------------------------------------------------------------------
# colour masks
# ---------------------------------------------------------------------------
def mask_blue(im):  # Origin default blue ~ (0-60, 95-130, 165-200)
    r, g_, b = im[..., 0], im[..., 1], im[..., 2]
    return (b - r > 70) & (b > 120) & (g_ < b - 20) & (r < 140)


def mask_red(im):
    r, g_, b = im[..., 0], im[..., 1], im[..., 2]
    return (r > 170) & (r - g_ > 90) & (r - b > 90)


def mask_yellow(im):  # ~ (220, 170, 40)
    r, g_, b = im[..., 0], im[..., 1], im[..., 2]
    return (r > 170) & (g_ > 120) & (g_ < 210) & (r - b > 100) & (r - g_ > 15)


def mask_dark(im, thr=90, sat=40):
    g = gray(im)
    s = im.max(axis=2) - im.min(axis=2)
    return (g < thr) & (s < sat)


# ---------------------------------------------------------------------------
# tracing
# ---------------------------------------------------------------------------
def column_stats(mask: np.ndarray, x0: int, x1: int, y0: int, y1: int, min_px: int = 1):
    """Per-column median/min/max row of mask pixels inside the box."""
    xs, med, lo, hi = [], [], [], []
    for x in range(x0, x1 + 1):
        ys = np.nonzero(mask[y0 : y1 + 1, x])[0]
        if len(ys) >= min_px:
            xs.append(x)
            med.append(np.median(ys) + y0)
            lo.append(ys.min() + y0)
            hi.append(ys.max() + y0)
    return np.array(xs), np.array(med), np.array(lo), np.array(hi)


def track(mask: np.ndarray, x0: int, x1: int, y0: int, y1: int, start: float, max_jump: float = 25,
          prefer: np.ndarray | None = None, step: int = 1, transpose: bool = False, max_gap: int = 40):
    """Follow a single curve column by column (or row by row if transpose).

    At each column the mask is split into runs; the run closest to the last
    accepted position is taken if within max_jump (the allowance grows with
    the gap since the last hit). ``prefer`` is an optional second mask: runs
    containing preferred pixels win over runs that do not (used to prefer the
    grey core of a curve over black dashed fit lines lying on it).
    """
    m = mask.T if transpose else mask
    pm = None if prefer is None else (prefer.T if transpose else prefer)
    if transpose:
        x0, x1, y0, y1 = y0, y1, x0, x1
    xs, cs, los, his = [], [], [], []
    last, last_x = start, None
    rng = range(x0, x1 + 1, step) if step > 0 else range(x0, x1 - 1, step)
    for x in rng:
        col = m[y0 : y1 + 1, x]
        rr = runs_1d(col)
        if not rr:
            continue
        gap = 1 if last_x is None else abs(x - last_x)
        if last_x is not None and gap > max_gap:
            break
        allow = max_jump * max(1.0, gap / 3)
        cands = []
        for a, b in rr:
            c = (a + b) / 2 + y0
            d = abs(c - last)
            if d > allow + (b - a) / 2:
                continue
            pref = 0 if pm is None else (0 if pm[y0 + a : y0 + b + 1, x].any() else 1)
            cands.append((pref, d, a + y0, b + y0, c))
        if not cands:
            continue
        cands.sort()
        pref, d, a, b, c = cands[0]
        xs.append(x); cs.append(c); los.append(a); his.append(b)
        last, last_x = c, x
    return np.array(xs), np.array(cs), np.array(los), np.array(his)


# ---------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------
def write_csv(name: str, header: list[str], cols: list[str], rows, fmt: list[str] | None = None):
    path = HERE / name
    with open(path, "w", newline="") as f:
        for h in header:
            for line in h.split("\n"):
                f.write(f"# {line}\n")
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            if fmt is None:
                w.writerow(r)
            else:
                w.writerow([("" if (v is None or (isinstance(v, float) and np.isnan(v))) else (fm % v if fm else v))
                            for v, fm in zip(r, fmt)])
    print(f"wrote {path.relative_to(REPO)}")
    return path


def overlay(name: str, im: np.ndarray, box, layers, ticks=(), title=""):
    """Save a check overlay: source crop + digitised points (in pixel coords)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x0, y0, x1, y1 = box
    crop = im[y0:y1, x0:x1].astype(np.uint8)
    h, w = crop.shape[:2]
    scale = 2.0 if w < 900 else 1.4
    fig = plt.figure(figsize=(w * scale / 100, h * scale / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(crop, extent=(x0 - 0.5, x1 - 0.5, y1 - 0.5, y0 - 0.5), alpha=0.55)
    for px, py, kw in layers:
        ax.plot(px, py, **kw)
    for tx, ty in ticks:
        ax.plot(tx, ty, "+", color="magenta", ms=14, mew=1.5)
    ax.set_xlim(x0 - 0.5, x1 - 0.5)
    ax.set_ylim(y1 - 0.5, y0 - 0.5)
    ax.axis("off")
    if title:
        ax.text(x0 + 5, y1 - 8, title, fontsize=9, color="k", backgroundcolor="w")
    CHECK.mkdir(exist_ok=True)
    fig.savefig(CHECK / name)
    plt.close(fig)


def log_bins(xmin, xmax, n):
    e = np.logspace(np.log10(xmin), np.log10(xmax), n + 1)
    return e, np.sqrt(e[:-1] * e[1:])


def lin_bins(xmin, xmax, n):
    e = np.linspace(xmin, xmax, n + 1)
    return e, 0.5 * (e[:-1] + e[1:])


# ===========================================================================
# 1. potentiostatic i(t), Figs 3a / 5a / 8a (log i, log t, right axis h)
# ===========================================================================
IT_PANELS = {
    # key: (figure file, page, E, frame (xl, xr, yt, yb), x tick approx, y tick approx,
    #       right tick approx, right tick values)
    "1p75V": ("figures/Figure 3.jpg", "Fig. 3a", "p. 6", 1.75, (154, 1002, 21, 458),
              [153.5, 366.5, 577.5, 790.5, 1002.0],
              [21, 75.5, 130, 184, 239, 294, 348, 404, 458],
              [20.5, 64.5, 108.5, 152.5, 196.5, 238.5, 283.5, 327.0, 370.5, 414.5, 458.5],
              np.round(np.arange(1.8, -0.21, -0.2), 1)),
    "1p90V": ("figures/Figure 5.jpg", "Fig. 5a", "p. 8", 1.90, (154, 1010, 22, 464),
              [154.0, 369.0, 582.0, 797.0, 1011.0],
              [22, 77, 132, 187, 242, 297, 353, 409, 464],
              [21.5, 109.5, 195.5, 283.0, 371.0, 457.5],
              np.array([15, 12, 9, 6, 3, 0.0])),
    "2p10V": ("figures/Figure 8.jpg", "Fig. 8a", "p. 10", 2.10, (157, 1023, 21, 468),
              [156.5, 373.5, 589.5, 807.0, 1023.5],
              [21, 77, 133, 188, 244, 300, 356, 412, 468],
              [21.5, 109.5, 199.0, 288.0, 377.5, 465.5],
              np.array([50, 40, 30, 20, 10, 0.0])),
}
IT_EXPECT = {  # analysis-report approximate values, for the console comparison only
    "1p75V": "i(1 s)~3.5e-4, i(1 ks)~8-9e-4, collapse ~4.4 ks, i(10 ks)~2e-5; h(10 ks)~1.62 um",
    "1p90V": "i(1 s)~5e-3, ~9e-3 at 140 s, ~2.5e-3 at 1 ks, sawtooth 4e-3..1.5e-2, i(10 ks)~1e-3; h(10 ks)~11 um",
    "2p10V": "i(1 s)~1e-1 to 300 s, ~5e-2 at 900 s, ~2e-2 1-3 ks, ~5e-3 at 10 ks; h 16/30/42 um at 1/3/10 ks",
}
SUMMARY: dict[str, str] = {}


def it_axes(g, spec):
    fig, panel, page, E, (xl, xr, yt, yb), xt, yt_, rt, rv = spec
    xc = tick_centres(g, "x", (yb + 3, yb + 9), xl - 12, xr + 12)
    yc = tick_centres(g, "y", (xl - 10, xl - 3), yt - 10, yb + 10)
    rc = tick_centres(g, "y", (xr + 3, xr + 10), yt - 10, yb + 10)
    ax_t = Axis(snap(xt, xc), 10.0 ** np.arange(0, 5), True, "t (s)")
    ax_i = Axis(snap(yt_, yc), 10.0 ** np.arange(0, -9, -1), True, "i (A/cm^2)")
    ax_h = Axis(snap(rt, rc), rv, False, "h_dissolved (um)")
    return ax_t, ax_i, ax_h


def segment_average(t_col, dt_col, i_col, t_first, i_first):
    """Mean current over [k, k+1] ks from a per-column trace; t<t_first uses i_first.

    The mean is taken over the covered part of each segment (columns with a
    trace); segments with <50 % coverage return NaN.
    """
    out = []
    for k in range(10):
        a, b = 1000.0 * k, 1000.0 * (k + 1)
        lo = np.clip(t_col - dt_col / 2, a, b)
        hi = np.clip(t_col + dt_col / 2, a, b)
        q = np.sum(i_col * (hi - lo))
        cov = np.sum(hi - lo)
        if k == 0:
            q += i_first * t_first
            cov += t_first
        out.append(q / cov if cov > 500.0 else np.nan)
    return np.array(out)


def do_it(key):
    spec = IT_PANELS[key]
    fig, panel, page, E, (xl, xr, yt, yb), *_ = spec
    im = load(fig)
    g = gray(im)
    ax_t, ax_i, ax_h = it_axes(g, spec)

    # --- blue i(t) trace: per-column median / envelope of blue pixels
    mb = mask_blue(im)
    xs, med, lo, hi = column_stats(mb, xl + 2, xr - 2, yt + 2, yb - 1)
    t = ax_t.to_data(xs)
    dt = ax_t.to_data(xs + 0.5) - ax_t.to_data(xs - 0.5)
    i_med, i_top, i_bot = ax_i.to_data(med), ax_i.to_data(lo), ax_i.to_data(hi)
    clipped = hi >= yb - 3  # trace touches the 1e-8 floor: |i| < 1e-8 or sign change (off a log axis)
    # line thickness of the trace (flat part, first decade)
    early = xs < ax_t.to_pix(10)
    lw = float(np.median(hi[early] - lo[early] + 1))
    s_i = sigma_data(ax_i, lw)
    s_t = sigma_data(ax_t, 1.0)

    # --- resample to 200 log-spaced bins in t
    edges, tc = log_bins(1.0, 1.0e4, 200)
    rows = []
    for k in range(200):
        sel = (t >= edges[k]) & (t < edges[k + 1])
        if not sel.any():
            continue
        rows.append((float(np.sqrt(edges[k] * edges[k + 1])) if sel.sum() > 1 else float(t[sel][0]),
                     float(10 ** np.median(np.log10(i_med[sel]))),
                     float(i_bot[sel].min()), float(i_top[sel].max()),
                     int(sel.sum()), int(clipped[sel].any())))
    rows = np.array(rows, dtype=float)

    # --- dark h_dissolved curve (right axis)
    md = mask_dark(im, thr=110, sat=45)
    hx, hc, _, _ = track(md, xl + 3, xr - 3, yt + 3, yb - 3, start=float(ax_h.to_pix(0.0)), max_jump=12)
    th, hh = ax_t.to_data(hx), ax_h.to_data(hc)
    hw = 3.0
    s_h = sigma_data(ax_h, hw)
    e2, _ = log_bins(1.0, 1.0e4, 100)
    hrows = []
    for k in range(100):
        sel = (th >= e2[k]) & (th < e2[k + 1])
        if sel.any():
            hrows.append((float(np.median(th[sel])), float(np.median(hh[sel]))))

    # --- 1 ks segment averages and cumulative Q from the per-column trace
    avg_med = segment_average(t, dt, i_med, 1.0, i_med[0])
    avg_top = segment_average(t, dt, i_top, 1.0, i_top[0])
    q_med = np.cumsum(avg_med * 1000.0)

    src = f"source: {PAPER}; {panel} ({page}); image {SRC_REL}/{fig}"
    common = [
        src,
        f"quantity: potentiostatic hold at E = +{E:.2f} V vs K+/K, 10 ks, Ni20Cr in FLiNaK 600 C",
        f"axes: t log10 (1..1e4 s); |i| log10 (1e-8..1 A/cm^2)",
        "calibration: " + ax_t.describe(),
        "calibration: " + ax_i.describe(),
        f"method: blue-pixel colour mask, per image column median row (i_A_cm2) and min/max rows (envelope); "
        f"columns binned into 200 log-spaced t bins (median of log i per bin, envelope = extreme over the bin)",
        f"uncertainty (1 sigma): i +/-{s_i:.3f} decade (x{10**s_i:.2f}) from tick-fit RMS + half line width "
        f"({lw:.0f} px) + 0.5 px; t +/-{s_t:.3f} decade. Within noisy bands the envelope, not sigma, "
        f"is the relevant spread",
        "notes: EIS (10 kHz-10 mHz) and a Pt CV were run every 1 ks at E_applied, so spikes/steps at "
        "1, 2, ... 9 ks are interruption artefacts. The plotted quantity is |i| on a log axis; "
        "clipped=1 marks bins where the trace reaches the 1e-8 floor (|i|<1e-8 or a sign change; the "
        "sign cannot be recovered from this panel). Bins near t=1 s contain 1-4 image columns, near 10 ks "
        "~40 s per column. " + AREA_NOTE + "; " + IR_NOTE,
    ]
    write_csv(f"fig{panel[5:].lower()}_it_{key}.csv",
              common, ["t_s", "i_A_cm2", "i_env_min_A_cm2", "i_env_max_A_cm2", "n_columns", "clipped"],
              rows.tolist(), ["%.5g", "%.4e", "%.4e", "%.4e", "%d", "%d"])

    hdr_h = [
        src,
        f"quantity: h_dissolved (authors' Faraday-law dissolution depth, Eq. 5-6) vs t at E = +{E:.2f} V vs K+/K "
        f"(black curve, right axis)",
        "axes: t log10 (1..1e4 s); h linear",
        "calibration: " + ax_t.describe(),
        "calibration: " + ax_h.describe(),
        "method: dark-pixel mask (gray<110, low saturation) with continuity tracking from h=0 at t=1 s; "
        "100 log-spaced t bins (median)",
        f"uncertainty (1 sigma): h +/-{s_h:.3g} um; t +/-{s_t:.3f} decade",
        "notes: derived by the authors from i(t) with unstated density and valences; given here only as a "
        "cross-check of their integration (compare Table II h_dissolved)",
    ]
    write_csv(f"fig{panel[5:].lower()}_hdissolved_{key}.csv", hdr_h, ["t_s", "h_um"], hrows, ["%.5g", "%.4g"])

    seg_rows = [(1000 * k, 1000 * (k + 1), avg_med[k], avg_top[k], q_med[k]) for k in range(10)]
    hdr_s = [
        src,
        f"quantity: 1 ks segment means of the digitised i(t) at E = +{E:.2f} V vs K+/K, and cumulative charge",
        "method: time-weighted mean over image columns (each column spans dt = t(x+1/2)-t(x-1/2)); "
        "0-1 s filled with i(1 s). i_mean_median uses the per-column median trace; i_mean_upper uses the "
        "per-column upper envelope (upper bound where the trace is a noisy band). Q_end = cumulative "
        "integral of the median trace.",
        f"uncertainty: segment means inherit the +/-{s_i:.3f} decade trace error (~{100*(10**s_i-1):.0f} %); "
        "segments containing a 1 ks interruption edge also carry the EIS/CV artefacts",
        "notes: " + ("|i| only; after the collapse the true signed mean may be ~0 or cathodic (see Fig. S5 signed "
                    "trace). " if key == "1p75V" else "") + AREA_NOTE,
    ]
    write_csv(f"fig{panel[5:].lower()}_it_{key}_1ks_averages.csv", hdr_s,
              ["t_start_s", "t_end_s", "i_mean_median_A_cm2", "i_mean_upper_A_cm2", "Q_end_C_cm2"],
              seg_rows, ["%d", "%d", "%.4e", "%.4e", "%.4g"])

    # overlay
    layers = [
        (xs, med, dict(color="red", lw=0.6)),
        (ax_t.to_pix(rows[:, 0]), ax_i.to_pix(rows[:, 1]), dict(ls="none", marker="o", ms=2.5, color="orange")),
        (hx, hc, dict(color="lime", lw=0.8)),
    ]
    ticks = [(p, yb + 6) for p in ax_t.pix] + [(xl - 6, p) for p in ax_i.pix] + [(xr + 6, p) for p in ax_h.pix]
    overlay(f"{panel[5:].lower()}_{key}.png", im, (xl - 40, yt - 15, xr + 45, yb + 25),
            layers, ticks, f"{panel}: red=column median, orange=binned CSV, green=h traced")

    def at(tq):
        j = np.argmin(np.abs(np.log10(t) - np.log10(tq)))
        return i_med[j]

    def hat(tq):
        j = np.argmin(np.abs(np.log10(th) - np.log10(tq)))
        return hh[j]

    SUMMARY[f"{panel} i(t) {key}"] = (
        f"i(1s)={at(1):.2e} i(10s)={at(10):.2e} i(100s)={at(100):.2e} i(900s)={at(900):.2e} i(3ks)={at(3500):.2e} "
        f"i(5ks)={at(5000):.2e} i(10ks)={at(9900):.2e} A/cm2; Q(10ks) from trace={q_med[-1]:.3g} C/cm2; "
        f"h(1ks)={hat(1000):.3g} h(10ks)={hat(9900):.3g} um; sigma_i={s_i:.3f} dec; "
        f"tick rms t/i/h = {ax_t.rms_px:.2f}/{ax_i.rms_px:.2f}/{ax_h.rms_px:.2f} px\n    expected: {IT_EXPECT[key]}"
    )
    SUMMARY[f"{panel} 1ks avg {key}"] = " ".join(f"{a:.2e}" for a in avg_med)


def bin_columns(t, y, lo, hi, edges, logy):
    """Median of y (in log if logy) and envelope over columns falling in each bin."""
    rows = []
    for k in range(len(edges) - 1):
        sel = (t >= edges[k]) & (t < edges[k + 1])
        if not sel.any():
            continue
        tc = float(np.median(t[sel]))
        yc = float(10 ** np.median(np.log10(y[sel]))) if logy else float(np.median(y[sel]))
        rows.append((tc, yc, float(np.min(lo[sel])), float(np.max(hi[sel])), int(sel.sum())))
    return rows


# ===========================================================================
# 1b. Fig. S5: replicate +1.75 V hold (black |i| log left axis, blue signed i linear right axis)
# ===========================================================================
def do_s5():
    fig = "supplements/SI_pages_300dpi/p-3.png"
    im = load(fig)
    g = gray(im)
    xl, xr, yt, yb = 628, 1810, 1165, 2092
    ax_t = Axis(snap([628, 923.5, 1219, 1514, 1809], tick_centres(g, "x", (yb + 4, yb + 12), xl - 15, xr + 15)),
                10.0 ** np.arange(0, 5), True, "t (s)")
    ax_a = Axis(snap([1165, 1296, 1429, 1562, 1694, 1827, 1959, 2092], tick_centres(g, "y", (xl - 12, xl - 4), yt - 10, yb + 10)),
                10.0 ** np.arange(-1, -9, -1), True, "|i| (A/cm^2)")
    rt = [1165.5, 1257.5, 1349.5, 1443.0, 1535.0, 1628.5, 1720.5, 1814.5, 1906.5, 2000.5, 2092.0]
    ax_s = Axis(snap(rt, tick_centres(g, "y", (xr + 4, xr + 12), yt - 10, yb + 10, frac=0.5)),
                np.round(np.arange(5e-4, -5.01e-4, -1e-4), 6), False, "i signed (A/cm^2)")

    mb = mask_blue(im)
    md = mask_dark(im, thr=100, sat=40) & ~mb
    # blank the inward tick marks along all four frame edges (they would bias per-column stats)
    for m in (md, mb):
        m[yb - 14 : yb + 1, :] = False
        m[yt : yt + 15, :] = False
        m[:, xl : xl + 14] = False
        m[:, xr - 3 : xr + 1] = False
    box = (xl + 3, xr - 3, yt + 15, yb - 1)
    bx, bmed, blo, bhi = column_stats(md, *box)
    sx, smed, slo, shi = column_stats(mb, *box)
    tb, ts = ax_t.to_data(bx), ax_t.to_data(sx)
    ia_med, ia_top, ia_bot = ax_a.to_data(bmed), ax_a.to_data(blo), ax_a.to_data(bhi)
    is_med, is_top, is_bot = ax_s.to_data(smed), ax_s.to_data(slo), ax_s.to_data(shi)
    lw_b = float(np.median((bhi - blo + 1)[tb < 10]))
    lw_s = float(np.median((shi - slo + 1)[ts < 3]))
    s_a = sigma_data(ax_a, lw_b)
    s_s = sigma_data(ax_s, lw_s)
    s_t = sigma_data(ax_t, 1.0)
    edges, _ = log_bins(1.0, 1.0e4, 200)
    rows_a = bin_columns(tb, ia_med, ia_bot, ia_top, edges, True)
    rows_s = bin_columns(ts, is_med, is_bot, is_top, edges, False)
    # ---- write
    src = f"source: {PAPER}; SI Fig. S5 (SI p. 3); image {SRC_REL}/{fig} (300 dpi render of SI.pdf page 3)"
    base = [src, "quantity: replicate potentiostatic hold at +1.75 V vs K+/K, 10 ks (same conditions as Fig. 3a)",
            "calibration: " + ax_t.describe()]
    write_csv("figS5_it_1p75V_abs.csv",
              base + ["axes: t log10; |i| log10 (1e-8..1e-1 A/cm^2), black curve, left axis",
                      "calibration: " + ax_a.describe(),
                      "method: dark-pixel mask (blue excluded), per-column median/min/max rows, 200 log-t bins",
                      f"uncertainty (1 sigma): |i| +/-{s_a:.3f} decade; t +/-{s_t:.3f} decade; in the noisy band "
                      "after 1 ks use the envelope. Where the blue trace is drawn over the black one (~200 s-1 ks) "
                      "black pixels are partly hidden; bins there have fewer columns",
                      "notes: the collapse comes at ~1 ks here vs ~4.4 ks in Fig. 3a (replicate scatter). EIS/CV "
                      "interruptions every 1 ks. " + AREA_NOTE],
              ["t_s", "abs_i_A_cm2", "abs_i_env_min_A_cm2", "abs_i_env_max_A_cm2", "n_columns"], rows_a,
              ["%.5g", "%.4e", "%.4e", "%.4e", "%d"])
    write_csv("figS5_it_1p75V_signed.csv",
              base + ["axes: t log10; signed i linear (-5e-4..5e-4 A/cm^2), blue curve, right axis",
                      "calibration: " + ax_s.describe(),
                      "method: blue colour mask, per-column median/min/max rows, 200 log-t bins",
                      f"uncertainty (1 sigma): i +/-{s_s:.2e} A/cm^2; t +/-{s_t:.3f} decade",
                      "notes: signed current shows the anodic-to-cathodic switch after ~1 ks. " + AREA_NOTE],
              ["t_s", "i_A_cm2", "i_env_min_A_cm2", "i_env_max_A_cm2", "n_columns"], rows_s,
              ["%.5g", "%.4e", "%.4e", "%.4e", "%d"])
    # segment means from the signed trace (linear axis: mean of the per-column median)
    dts = ax_t.to_data(sx + 0.5) - ax_t.to_data(sx - 0.5)
    avg = segment_average(ts, dts, is_med, 1.0, is_med[0])
    dtb = ax_t.to_data(bx + 0.5) - ax_t.to_data(bx - 0.5)
    avg_abs = segment_average(tb, dtb, ia_med, 1.0, ia_med[0])
    write_csv("figS5_it_1p75V_1ks_averages.csv",
              [src, "quantity: 1 ks segment means of the digitised Fig. S5 traces (+1.75 V replicate)",
               "method: time-weighted mean over image columns; 0-1 s filled with the 1 s value. i_mean_signed from "
               "the blue linear trace (per-column median); abs_i_mean from the black log trace (per-column median). "
               "Q_end = cumulative integral of the signed trace",
               f"uncertainty: signed mean +/-{s_s:.1e} A/cm^2 (trace), abs mean +/-{100*(10**s_a-1):.0f} %",
               "notes: " + AREA_NOTE],
              ["t_start_s", "t_end_s", "i_mean_signed_A_cm2", "abs_i_mean_A_cm2", "Q_end_C_cm2"],
              [(1000 * k, 1000 * (k + 1), avg[k], avg_abs[k], np.cumsum(avg * 1000)[k]) for k in range(10)],
              ["%d", "%d", "%.4e", "%.4e", "%.4g"])
    ticks = [(p, yb + 8) for p in ax_t.pix] + [(xl - 8, p) for p in ax_a.pix] + [(xr + 8, p) for p in ax_s.pix]
    overlay("S5_1p75V.png", im, (xl - 40, yt - 20, xr + 50, yb + 30),
            [(bx, bmed, dict(color="red", lw=0.6)), (sx, smed, dict(color="orange", lw=0.6)),
             (ax_t.to_pix([r[0] for r in rows_a]), ax_a.to_pix([r[1] for r in rows_a]), dict(ls="none", marker="o", ms=2, color="magenta")),
             (ax_t.to_pix([r[0] for r in rows_s]), ax_s.to_pix([r[1] for r in rows_s]), dict(ls="none", marker="o", ms=2, color="lime"))],
            ticks, "Fig S5: red=|i| column median, magenta=|i| CSV; orange=signed median, green=signed CSV")

    def at(tt, yy, tq):
        return yy[np.argmin(np.abs(np.log10(tt) - np.log10(tq)))]
    SUMMARY["Fig. S5 +1.75 V replicate"] = (
        f"|i|(1s)={at(tb, ia_med, 1):.2e} |i|(100s)={at(tb, ia_med, 100):.2e} |i|(900s)={at(tb, ia_med, 900):.2e} "
        f"|i|(5ks)={at(tb, ia_med, 5000):.2e} |i|(10ks)={at(tb, ia_med, 9500):.2e}; signed i(1s)={at(ts, is_med, 1):.2e} "
        f"i(5ks)={at(ts, is_med, 5000):.2e}; seg means signed: " + " ".join(f"{a:.1e}" for a in avg)
        + f"; sigma |i| {s_a:.3f} dec, signed {s_s:.1e}; tick rms {ax_t.rms_px:.2f}/{ax_a.rms_px:.2f}/{ax_s.rms_px:.2f} px"
        "\n    expected: |i|~3e-4 at 1 s, ~2e-4 to 100 s, ~1e-4 200 s-1 ks, drop at ~1 ks, 3e-5..1e-4 by 5-10 ks")


# ===========================================================================
# 1c. Fig. S7: holds with/without 1 wt% NiF2 (linear i, linear t)
# ===========================================================================
S7_PANELS = {
    "a": dict(E="1p90V", xl=493, yb=709, yt=330, xr=1000, xband=(711, 718), yband=(484, 491),
              xt=[492.5 + 49.25 * k for k in range(11)], xv=np.arange(0, 10001, 1000.0),
              yt_=[346.5 + 20.1 * k for k in range(19)], legend=(600, 610, 990, 690)),
    "b": dict(E="2p10V", xl=496, yb=1203, yt=800, xr=1000, xband=(1206, 1213), yband=(486, 494),
              xt=[495.5 + 96.6 * k for k in range(6)], xv=np.arange(0, 10001, 2000.0),
              yt_=[814 + 21.6 * k for k in range(19)], legend=(580, 1105, 990, 1185)),
}


def do_s7(which):
    P = S7_PANELS[which]
    fig = "supplements/SI_pages_300dpi/p-5.png"
    im = load(fig)
    g = gray(im)
    xl, xr, yt, yb = P["xl"], P["xr"], P["yt"], P["yb"]
    ax_t = Axis(snap(P["xt"], tick_centres(g, "x", P["xband"], xl - 15, xr + 20, thr=128, mode="min"), tol=5),
                P["xv"], False, "t (s)")
    ax_i = Axis(snap(P["yt_"], tick_centres(g, "y", P["yband"], yt - 20, yb + 10, thr=128, mode="min"), tol=4),
                np.round(0.03 - 0.005 * np.arange(19), 4), False, "i (A/cm^2)")
    lx0, ly0, lx1, ly1 = P["legend"]
    mr = mask_red(im)
    md = mask_dark(im, thr=120, sat=40) & ~mr
    for m in (mr, md):
        m[ly0:ly1, lx0:lx1] = False
        m[yt - 20 : yt + 45, xl : xl + 75] = False  # panel label "(a)"/"(b)"
    box = (xl + 3, int(ax_t.to_pix(10000)) + 1, yt, yb - 3)
    out = {}
    for name, m in (("noNiF2", md), ("1wtNiF2", mr)):
        xs, med, lo, hi = column_stats(m, *box)
        t = ax_t.to_data(xs)
        keep = t >= 0
        xs, med, lo, hi, t = xs[keep], med[keep], lo[keep], hi[keep], t[keep]
        i_med, i_top, i_bot = ax_i.to_data(med), ax_i.to_data(lo), ax_i.to_data(hi)
        lw = float(np.median(hi - lo + 1))
        s_i = sigma_data(ax_i, min(lw, 4.0))
        s_t = sigma_data(ax_t, 1.0)
        edges, _ = lin_bins(0.0, 10000.0, 200)
        rows = bin_columns(t, i_med, i_bot, i_top, edges, False)
        E = P["E"]
        desc = {"noNiF2": "FLiNaK without NiF2 (black/dark-grey curve)", "1wtNiF2": "FLiNaK + 1 wt% NiF2 (red curve)"}[name]
        src = f"source: {PAPER}; SI Fig. S7{which} (SI p. 5); image {SRC_REL}/{fig} (300 dpi render of SI.pdf page 5)"
        write_csv(f"figS7{which}_it_{E}_{name}.csv",
                  [src, f"quantity: i(t) at +{E[0]}.{E[2:4]} V vs K+/K, 10 ks, {desc}",
                   "axes: t linear (0..10000 s); i linear (-0.06..0.03 A/cm^2)",
                   "calibration: " + ax_t.describe(), "calibration: " + ax_i.describe(),
                   ("method: dark-pixel mask (red excluded)" if name == "noNiF2" else "method: red colour mask")
                   + ", legend box blanked, per-column median/min/max rows, 200 linear t bins",
                   f"uncertainty (1 sigma): i +/-{s_i:.1e} A/cm^2 ({ax_i.per_px():.1e} A/cm^2 per px; source is a "
                   f"~200 ppi raster, so features < ~1e-3 A/cm^2 are not resolved); t +/-{s_t:.0f} s",
                   "notes: " + ("no-NiF2 replicate; compare the Fig. 5a/8a traces (replicate discrepancy). " if name == "noNiF2" else
                                "negative i = net cathodic (Ni(II) plating). ") + AREA_NOTE],
                  ["t_s", "i_A_cm2", "i_env_min_A_cm2", "i_env_max_A_cm2", "n_columns"], rows,
                  ["%.5g", "%.4e", "%.4e", "%.4e", "%d"])
        out[name] = (xs, med, t, i_med, rows, s_i)
    ticks = [(p, yb + 5) for p in ax_t.pix] + [(xl - 5, p) for p in ax_i.pix]
    overlay(f"S7{which}.png", im, (xl - 45, yt - 10, xr + 15, yb + 25),
            [(out["noNiF2"][0], out["noNiF2"][1], dict(color="blue", lw=0.8)),
             (out["1wtNiF2"][0], out["1wtNiF2"][1], dict(color="lime", lw=0.8)),
             (ax_t.to_pix([r[0] for r in out["noNiF2"][4]]), ax_i.to_pix([r[1] for r in out["noNiF2"][4]]), dict(ls="none", marker="o", ms=2, color="cyan")),
             (ax_t.to_pix([r[0] for r in out["1wtNiF2"][4]]), ax_i.to_pix([r[1] for r in out["1wtNiF2"][4]]), dict(ls="none", marker="o", ms=2, color="orange"))],
            ticks, f"Fig S7{which}: blue/cyan = no NiF2, green/orange = +1 wt% NiF2")

    def at(name, tq):
        t, i = out[name][2], out[name][3]
        return i[np.argmin(np.abs(t - tq))]
    SUMMARY[f"Fig. S7{which} {P['E']}"] = " ; ".join(
        f"{n}: i(50s)={at(n, 50):.4f} i(500s)={at(n, 500):.4f} i(2ks)={at(n, 2000):.4f} i(5ks)={at(n, 5000):.4f} "
        f"i(10ks)={at(n, 9950):.4f}" for n in out) + f"; sigma_i={out['noNiF2'][5]:.1e}; tick rms t/i {ax_t.rms_px:.2f}/{ax_i.rms_px:.2f} px"


# ===========================================================================
# 2. Fig. 12: cumulative charge Q(t), log-log
# ===========================================================================
def do_fig12():
    fig = "figures/Figure 12.jpg"
    im = load(fig)
    g = gray(im)
    xl, xr, yt, yb = 242, 1520, 25, 1061
    ax_t = Axis(snap([239.75, 561.5, 880, 1200.5, 1520.5], tick_centres(g, "x", (1077, 1085), 200, 1565)),
                10.0 ** np.arange(0, 5), True, "t (s)")
    ax_q = Axis(snap([31, 160.25, 289.25, 418, 547.5, 676.5, 805.5, 935, 1064], tick_centres(g, "y", (218, 229), 0, 1100)),
                10.0 ** np.arange(3, -6, -1), True, "Q (C/cm^2)")
    s_t = sigma_data(ax_t, 1.0)
    sat = im.max(axis=2) - im.min(axis=2)
    grey_core = (g > 35) & (g < 105) & (sat < 30)
    dark = (g < 110) & (sat < 30)
    curves = {
        "2p10V": ("blue curve", mask_blue(im), None, 0.05),
        "1p90V": ("red curve", mask_red(im), None, 2.4e-3),
        "1p75V": ("dark-grey curve (black dashed fit lines excluded by grey level where separable)", dark, grey_core, 1.7e-4),
    }
    edges, _ = log_bins(1.0, 1.0e4, 200)
    lay = []
    expect = {"1p75V": "Q(1s)~1.7e-4, Q(1ks)~0.8, Q(2ks)~1.5, plateau ~2.1 from 4 ks",
              "1p90V": "Q(1s)~2.5e-3, Q(100s)~0.6, Q(1ks)~3.8, Q(10ks)~42",
              "2p10V": "Q(1s)~5e-2, Q(100s)~8, Q(1ks)~60, Q(10ks)~150"}
    for key, (desc, m, pref, q0) in curves.items():
        xs, cs, lo, hi = track(m, xl + 3, xr - 1, yt, yb - 4, start=float(ax_q.to_pix(q0)), max_jump=10, prefer=pref)
        t, q = ax_t.to_data(xs), ax_q.to_data(cs)
        lw = float(np.median(hi - lo + 1))
        s_q = sigma_data(ax_q, min(lw, 8))
        rows = bin_columns(t, q, ax_q.to_data(hi), ax_q.to_data(lo), edges, True)
        E = f"+{key[0]}.{key[2:4]}"
        write_csv(f"fig12_Q_{key}.csv",
                  [f"source: {PAPER}; Fig. 12 (p. 13); image {SRC_REL}/{fig}",
                   f"quantity: cumulative anodic charge Q_consumed(t) at {E} V vs K+/K ({desc})",
                   "axes: t log10 (1..1e4 s); Q log10 (1e-5..1e3 C/cm^2)",
                   "calibration: " + ax_t.describe(), "calibration: " + ax_q.describe(),
                   "method: colour/grey mask with column-by-column continuity tracking from t=1 s (avoids the "
                   "in-plot labels); run centre per column; 200 log-t bins (median of log Q)",
                   f"uncertainty (1 sigma): Q +/-{s_q:.3f} decade (x{10**s_q:.2f}); t +/-{s_t:.3f} decade. "
                   "Where a black dashed fit line lies on the curve the traced centre can shift by up to half a "
                   "line width",
                   "notes: integral of i(t) by the authors (includes EIS/CV interruption periods as plotted). "
                   "Paper: slope 1 (1.75 V), 0.985 (1.90 V), 1 -> 0.5 at 409 s (2.10 V). " + AREA_NOTE],
                  ["t_s", "Q_C_cm2", "Q_env_min_C_cm2", "Q_env_max_C_cm2", "n_columns"], rows,
                  ["%.5g", "%.4e", "%.4e", "%.4e", "%d"])
        col = {"2p10V": "orange", "1p90V": "lime", "1p75V": "magenta"}[key]
        lay.append((xs, cs, dict(color=col, lw=1.0)))

        def at(tq):
            return q[np.argmin(np.abs(np.log10(t) - np.log10(tq)))]
        # local log-log slopes
        def slope(t1, t2):
            return (np.log10(at(t2)) - np.log10(at(t1))) / (np.log10(t2) - np.log10(t1))
        SUMMARY[f"Fig. 12 Q {key}"] = (
            f"Q(1s)={at(1):.2e} Q(10s)={at(10):.2e} Q(100s)={at(100):.3g} Q(1ks)={at(1000):.3g} "
            f"Q(2ks)={at(2000):.3g} Q(10ks)={at(9900):.3g} C/cm2; slope 10-100s={slope(10, 100):.2f}, "
            f"1k-10k={slope(1000, 9900):.2f}; t range {t.min():.2g}-{t.max():.3g} s; sigma {s_q:.3f} dec"
            f"\n    expected: {expect[key]}")
    ticks = [(p, 1081) for p in ax_t.pix] + [(224, p) for p in ax_q.pix]
    overlay("12_Q.png", im, (180, 0, 1565, 1110), lay, ticks, "Fig 12: traced Q(t) curves")


# ===========================================================================
# 3. Fig. 1b (E vs log|i|, 1 mV/s LSV) and Fig. 1c (linear i vs E)
# ===========================================================================
def sel_from_runs(mask, runs_by_row):
    sel = np.zeros_like(mask)
    for r, a, b in runs_by_row:
        sel[int(r), int(a) : int(b) + 1] = True
    return sel & mask


def curve_points(sel, thick):
    """Centre-line points of a curve given its isolated pixel set ``sel``.

    Steep parts are sampled per row (short row runs), shallow parts per column
    (short column runs); both sets are returned together as (x, y) pixels.
    """
    T = 1.6 * thick
    pts = []
    for r in np.nonzero(sel.any(axis=1))[0]:
        for a, b in runs_1d(sel[r, :]):
            if b - a + 1 <= T:
                pts.append(((a + b) / 2, float(r)))
    for c in np.nonzero(sel.any(axis=0))[0]:
        for a, b in runs_1d(sel[:, c]):
            if b - a + 1 <= T:
                pts.append((float(c), (a + b) / 2))
    return np.array(sorted(set(pts)))


def order_path(pts, start, max_step=14.0):
    """Greedy nearest-neighbour chain through centre points, from ``start``."""
    n = len(pts)
    used = np.zeros(n, bool)
    cur = np.asarray(start, float)
    out = []
    for _ in range(n):
        d = np.hypot(pts[:, 0] - cur[0], pts[:, 1] - cur[1])
        d[used] = np.inf
        k = int(np.argmin(d))
        if not np.isfinite(d[k]) or (out and d[k] > max_step):
            break
        used[k] = True
        out.append(pts[k])
        cur = pts[k]
        # retire points already passed (within half a line width of the current point)
        used |= d < 1.0
    return np.array(out)


def resample_path(path, n):
    """Average an ordered path into <= n bins of equal arc length."""
    if len(path) <= n:
        return path
    seg = np.hypot(*np.diff(path, axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    edges = np.linspace(0, s[-1] + 1e-9, n + 1)
    out = []
    for k in range(n):
        m = (s >= edges[k]) & (s < edges[k + 1])
        if m.any():
            out.append(path[m].mean(axis=0))
    return np.array(out)


def end_start(mask, E_row, x_guess, which, win=18, xwin=45):
    """Extreme row (top: min, bottom: max) of curve pixels near (E_row, x_guess)."""
    r0, r1 = int(E_row) - win, int(E_row) + win
    x0, x1 = int(x_guess) - xwin, int(x_guess) + xwin
    rr, cc = np.nonzero(mask[r0:r1, x0:x1])
    if len(rr) == 0:
        raise RuntimeError("no curve pixels near start")
    r = (rr.min() if which == "top" else rr.max()) + r0
    c = cc[(rr + r0) == r].mean() + x0
    return int(r), float(c)


def trace_rows(mask, r_from, r_to, x0, x1, x_start, max_jump):
    step = 1 if r_to >= r_from else -1
    xs, cs, lo, hi = track(mask, x0, x1, r_from, r_to, start=x_start, max_jump=max_jump,
                           transpose=True, step=step)
    # (track returns row index as xs, column centre as cs when transposed)
    return [(int(r), int(a), int(b)) for r, a, b in zip(xs, lo, hi)]


def thin_along(pts, key, n):
    """Sort points by a scalar path parameter and average into <= n bins."""
    order = np.argsort(key)
    pts, key = pts[order], key[order]
    if len(pts) <= n:
        return pts
    edges = np.linspace(key[0], key[-1] + 1e-9, n + 1)
    out = []
    for k in range(n):
        s = (key >= edges[k]) & (key < edges[k + 1])
        if s.any():
            out.append(pts[s].mean(axis=0))
    return np.array(out)


def do_fig1b():
    fig = "figures/Figure 1.jpg"
    im = load(fig)
    g = gray(im)
    xl, xr, yt, yb = 690, 1260, 20, 855
    ax_i = Axis(snap([689.5, 760.5, 832.5, 903.5, 974.5, 1046.5, 1117.5, 1189.5, 1260.5],
                     tick_centres(g, "x", (865, 871), 660, 1270)), 10.0 ** np.arange(-7, 2), True, "|i| (A/cm^2)")
    ax_E = Axis(snap([19.5 + 52.25 * k for k in range(17)], tick_centres(g, "y", (678, 687), 0, 880, mode="min")),
                np.round(4.0 - 0.25 * np.arange(17), 2), False, "E (V vs K+/K)")
    s_E = sigma_data(ax_E, 5.0)
    s_i = sigma_data(ax_i, 5.0)
    sat = im.max(axis=2) - im.min(axis=2)
    masks = {"Ni20Cr": (g < 90) & (sat < 40), "Ni": mask_blue(im) | ((im[..., 2] > 100) & (im[..., 2] - im[..., 0] > 60)),
             "Cr": mask_red(im)}
    for m in masks.values():  # blank frame lines/ticks and the legend box
        m[:, : xl + 6] = False
        m[:, xr - 6 :] = False
        m[: yt + 6, :] = False
        m[yb - 6 :, :] = False
        m[665:825, 670:1000] = False
    # (curve, E_top_start, i_top_start, E_bottom_start, i_bottom_start, Ecorr search window rows)
    spec = {
        "Ni20Cr": (3.22, 0.13, 1.35, 2.0e-3, (470, 525)),
        "Ni": (3.92, 0.021, 1.57, 2.5e-4, (425, 465)),
        "Cr": (2.17, 0.19, 0.51, 0.19, (640, 675)),
    }
    lay, summ = [], []
    colours = {"Ni20Cr": "orange", "Ni": "cyan", "Cr": "lime"}
    for name, (Et, it, Eb, ib, (r0, r1)) in spec.items():
        m = masks[name]
        # Ecorr row = widest run of the curve colour inside the window
        wid = [max([b - a + 1 for a, b in runs_1d(m[r, xl:xr])] or [0]) for r in range(r0, r1)]
        rc = r0 + int(np.argmax(wid))
        top, xt0 = end_start(m, float(ax_E.to_pix(Et)), float(ax_i.to_pix(it)), "top")
        bot, xb0 = end_start(m, float(ax_E.to_pix(Eb)), float(ax_i.to_pix(ib)), "bottom")
        an = trace_rows(m, top, rc, xl, xr, xt0, 60)
        ca = trace_rows(m, bot, rc + 1, xl, xr, xb0, 60)
        thick = float(np.median([b - a + 1 for _, a, b in an + ca]))
        thick = min(max(thick, 3.0), 8.0)
        for branch, runs, sign in (("anodic", an, 1), ("cathodic", ca, -1)):
            pts = curve_points(sel_from_runs(m, runs), thick)
            if branch == "anodic":
                pts = pts[pts[:, 1] <= rc + thick / 2]
                path = order_path(pts, (xt0, top), max_step=45)
            else:
                pts = pts[pts[:, 1] >= rc - thick / 2]
                path = order_path(pts, (xb0, bot), max_step=45)
            pts = resample_path(path, 220)
            E = ax_E.to_data(pts[:, 1])
            ii = ax_i.to_data(pts[:, 0])
            # keep path order but report from E_corr outwards
            E, ii, pts = E[::-1], ii[::-1], pts[::-1]
            ecorr_flag = (np.abs(pts[:, 1] - rc) <= thick).astype(int)
            write_csv(f"fig1b_lsv_{name}_{branch}.csv",
                      [f"source: {PAPER}; Fig. 1b (p. 4); image {SRC_REL}/{fig}",
                       f"quantity: 1 mV/s linear sweep voltammogram, {name} "
                       f"({'black' if name == 'Ni20Cr' else 'blue' if name == 'Ni' else 'red'} curve), {branch} branch, "
                       "E vs log10|i|",
                       "axes: |i| log10 (1e-7..10 A/cm^2, x); E linear (0..4 V vs K+/K, y)",
                       "calibration: " + ax_i.describe(), "calibration: " + ax_E.describe(),
                       "method: colour/dark mask; the curve pixel set is isolated by row-by-row continuity tracking "
                       "(from the branch end towards E_corr); centre line sampled per row where steep and per column "
                       "where shallow; points chained along the path (nearest neighbour) and averaged into <= 220 "
                       "equal arc-length bins; rows run from E_corr outwards along the curve (E is not monotonic "
                       "where the curve folds back)",
                       f"uncertainty (1 sigma): E +/-{s_E:.3f} V, log10|i| +/-{s_i:.3f} decade (tick RMS + half "
                       f"line width ~{thick:.0f} px + 0.5 px)",
                       "notes: near_Ecorr=1 marks points on the horizontal segment at E_corr where the current passes "
                       "through zero (log|i| there is not a measured value). Noisy excursions (e.g. pure Ni 2.4-2.55 V) "
                       "are reduced to a single centre line. Methods (p. 3): the anodic part of the E-log(i) result "
                       "was corrected for iR and cathodic current; it is not stated whether this panel shows the "
                       "corrected or raw data (compare Fig. 1c). " + AREA_NOTE],
                      ["E_V_vs_KK", "abs_i_A_cm2", "near_Ecorr"],
                      list(zip(E, ii, ecorr_flag)), ["%.4f", "%.4e", "%d"])
            lay.append((pts[:, 0], pts[:, 1], dict(ls="none", marker=".", ms=3, color=colours[name])))
            if name == "Ni20Cr" and branch == "anodic":
                def i_at(Eq):
                    ok = ecorr_flag == 0
                    j = np.argmin(np.abs(E[ok] - Eq))
                    return ii[ok][j]
                summ.append("Ni20Cr anodic: " + " ".join(f"i({e:.2f})={i_at(e):.2e}" for e in (1.75, 1.8, 1.9, 1.95, 2.1, 2.3, 2.37, 3.2)))
        summ.append(f"{name} Ecorr={float(ax_E.to_data(rc)):.3f} V")
    ticks = [(p, 868) for p in ax_i.pix] + [(682, p) for p in ax_E.pix]
    overlay("1b_lsv.png", im, (640, 0, 1275, 900), lay, ticks, "Fig 1b: orange=Ni20Cr, cyan=Ni, green=Cr")
    SUMMARY["Fig. 1b LSV"] = "; ".join(summ) + (
        f"; sigma E {s_E:.3f} V, log i {s_i:.3f} dec; tick rms i/E {ax_i.rms_px:.2f}/{ax_E.rms_px:.2f} px"
        "\n    expected: Ecorr Ni20Cr~1.72 Ni~1.96 Cr~0.95; Ni20Cr ~1e-3 at 1.8, ~1e-2 at 1.95, ~5e-2 at 2.1, knee ~0.1 at 2.3-2.4, ~0.2 at 3.2")


def do_fig1c():
    fig = "figures/Figure 1.jpg"
    im = load(fig)
    g = gray(im)
    xl, xr, yt, yb = 1489, 2064, 21, 861
    ax_E = Axis(snap([1534 + 45.95 * k for k in range(12)], tick_centres(g, "x", (866, 874), 1470, 2067, mode="min")),
                np.round(1.6 + 0.1 * np.arange(12), 2), False, "E (V vs K+/K)")
    ax_i = Axis(snap([50.5 + 61.2 * k for k in range(14)], tick_centres(g, "y", (1476, 1485), 0, 880, mode="min")),
                np.round(0.12 - 0.01 * np.arange(14), 3), False, "i (A/cm^2)")
    sat = im.max(axis=2) - im.min(axis=2)
    masks = {
        "corrected": (mask_yellow(im), 1.87, 0.001, "yellow curve: after iR and cathodic-current correction"),
        "as_measured": ((g < 90) & (sat < 40), 1.93, 0.001, "black curve: as measured"),
        "low_E_segment": (mask_blue(im) | ((im[..., 2] > 100) & (im[..., 2] - im[..., 0] > 60)), 1.56, -0.002,
                          "blue segment at the low-E end (1.5-~1.9 V); not identified in the caption, presumably the "
                          "common/cathodic part of the sweep before the two curves diverge"),
    }
    lay, summ = [], []
    s_E = sigma_data(ax_E, 1.0)
    for name, (m, E0, i0, desc) in masks.items():
        m = m.copy()
        m[:, : xl + 5] = False
        m[:, xr - 4 :] = False
        m[: yt + 3, :] = False
        m[yb - 4 :, :] = False
        x_start = int(round(float(ax_E.to_pix(E0))))
        if name == "corrected":
            # the iR-corrected curve folds back in E (E - iR is not monotonic), so trace it as a 2D path
            yy, xx = np.nonzero(m)
            k0 = np.argmin(np.hypot(xx - ax_E.to_pix(E0), yy - ax_i.to_pix(i0)))
            thick = float(np.median([b - a + 1 for c in range(int(ax_E.to_pix(2.05)), int(ax_E.to_pix(2.25)))
                                     for a, b in runs_1d(m[:, c])]))
            thick = min(max(thick, 4.0), 9.0)
            path = order_path(curve_points(m, thick), (xx[k0], yy[k0]), max_step=16)
            path = resample_path(path, 250)
            xs, cs = path[:, 0], path[:, 1]
            lo = hi = cs
        else:
            xs, cs, lo, hi = track(m, x_start, xr - 5, yt + 3, yb - 5, start=float(ax_i.to_pix(i0)), max_jump=18, max_gap=25)
            if name == "low_E_segment":  # also trace leftwards from the start
                xs2, cs2, lo2, hi2 = track(m, x_start - 1, xl + 6, yt + 3, yb - 5, start=float(ax_i.to_pix(i0)),
                                           max_jump=18, step=-1)
                xs, cs, lo, hi = (np.concatenate([xs2[::-1], xs]), np.concatenate([cs2[::-1], cs]),
                                  np.concatenate([lo2[::-1], lo]), np.concatenate([hi2[::-1], hi]))
            thick = float(np.median(hi - lo + 1))
        s_i = sigma_data(ax_i, min(thick, 8))
        E, ii = ax_E.to_data(xs), ax_i.to_data(cs)
        clip = (np.asarray(lo) <= yt + 6).astype(int)
        if name == "corrected":
            rows = [(float(a), float(b), int(c)) for a, b, c in zip(E, ii, clip)]
        else:
            edges, _ = lin_bins(E.min(), E.max() + 1e-9, min(200, len(E)))
            rows = []
            for k in range(len(edges) - 1):
                s_ = (E >= edges[k]) & (E < edges[k + 1])
                if s_.any():
                    rows.append((float(E[s_].mean()), float(ii[s_].mean()), int(clip[s_].any())))
        write_csv(f"fig1c_lsv_Ni20Cr_{name}.csv",
                  [f"source: {PAPER}; Fig. 1c (p. 4); image {SRC_REL}/{fig}",
                   f"quantity: 1 mV/s LSV of Ni20Cr, linear i vs E; {desc}",
                   "axes: E linear (1.5..2.75 V vs K+/K, x); i linear (-0.01..0.125 A/cm^2, y)",
                   "calibration: " + ax_E.describe(), "calibration: " + ax_i.describe(),
                   ("method: yellow colour mask; centre points (row/column short runs) chained along the path by "
                    "nearest neighbour from the low-E end and averaged into 250 equal arc-length bins; rows are in "
                    "path order (E is not monotonic: the corrected curve folds back)" if name == "corrected" else
                    "method: colour mask (blue) or dark mask (black), column-by-column continuity tracking "
                    "(skips the in-plot arrow and labels), run centre per column, <= 200 E bins"),
                   f"uncertainty (1 sigma): i +/-{s_i:.4f} A/cm^2, E +/-{s_E:.4f} V",
                   "notes: clipped=1: the curve leaves the top of the plot (i > 0.125 A/cm^2), values there are the "
                   "frame edge, not data. Correction method (iR + cathodic current, refs 25, 44) and R used are not "
                   "given. " + AREA_NOTE],
                  ["E_V_vs_KK", "i_A_cm2", "clipped"], rows, ["%.4f", "%.5f", "%d"])
        lay.append((xs, cs, dict(color={"corrected": "blue", "as_measured": "red", "low_E_segment": "magenta"}[name], lw=1,
                                  marker="." if name == "corrected" else None, ms=3)))
        E_arr = np.array([r[0] for r in rows]); i_arr = np.array([r[1] for r in rows]); c_arr = np.array([r[2] for r in rows])
        ok = c_arr == 0
        j = np.argmax(np.where(ok, i_arr, -1))
        summ.append(f"{name}: E range {E_arr.min():.3f}-{E_arr.max():.3f}; max unclipped i={i_arr[j]:.4f} at E={E_arr[j]:.3f}; "
                    + " ".join(f"i({e})={i_arr[np.argmin(np.abs(E_arr - e))]:.4f}" for e in (1.9, 2.0, 2.1, 2.2, 2.4, 2.5, 2.6))
                    + f"; clipped pts={int(c_arr.sum())}; sigma_i={s_i:.4f}")
    ticks = [(p, 870) for p in ax_E.pix] + [(1480, p) for p in ax_i.pix]
    overlay("1c_lsv.png", im, (1440, 0, 2067, 900), lay, ticks, "Fig 1c: blue=corrected(yellow), red=as measured(black), magenta=blue seg")
    SUMMARY["Fig. 1c LSV"] = "\n    ".join(summ) + (
        f"\n    tick rms E/i {ax_E.rms_px:.2f}/{ax_i.rms_px:.2f} px"
        "\n    expected: corrected onset ~1.85, peak ~0.087 at ~2.15, dip ~0.045 at ~2.4; as-measured onset ~1.95, peak ~0.087 at ~2.5")


# ===========================================================================
# 4. Tables (transcribed from paper.txt / SI.txt, checked against the page images)
# ===========================================================================
TABLE_SRC_MAIN = f"source: {PAPER}; transcribed from {SRC_REL}/paper.txt, checked against paper.pdf"
TABLE_SRC_SI = (f"source: {PAPER}, Supplementary Material; transcribed from {SRC_REL}/supplements/SI.txt, "
                f"checked against {SRC_REL}/supplements/SI_pages_300dpi/p-7.png and p-8.png")
EXACT = "uncertainty: exact transcription of printed values (no digitisation error); stated +/- are the authors' spreads"


def write_tables():
    write_csv("table1_eds_plan_view.csv",
              [TABLE_SRC_MAIN, "table: Table I (p. 8), plan-view EDS point analysis (wt%) after 10 ks holds",
               "columns: point = EDS point number in Figs. 4b/6b/9b; E in V vs K+/K; Ni, Cr in wt%",
               "notes: point 1 = ligament; point 2 = substrate/bare surface; point 3 = partly dealloyed grain "
               "(1.75 V) or grain boundary (1.90, 2.10 V) per the text. Authors: values are averaged estimates",
               EXACT],
              ["point", "E_V_vs_KK", "Ni_wt_pct", "Cr_wt_pct"],
              [(1, 1.75, 96.3, 3.7), (2, 1.75, 83.8, 16.2), (3, 1.75, 92.5, 7.5),
               (1, 1.90, 100, 0), (2, 1.90, 88.1, 11.9), (3, 1.90, 97.7, 2.3),
               (1, 2.10, 98.0, 2.0), (2, 2.10, 79.8, 20.2), (3, 2.10, 84.6, 15.4)])
    write_csv("table2_depth_ligament.csv",
              [TABLE_SRC_MAIN, "table: Table II (p. 12), after 10 ks potentiostatic hold",
               "columns: E in V vs K+/K; h_dissolved = Faraday-law depth from the passed charge (Eq. 5-6; density and "
               "valences not stated); w = measured dealloyed-layer thickness (cross-section); lambda = ligament width "
               "(plan view); *_sd = the +/- printed by the authors",
               "notes: the table title mentions 'Total Charge Consumed' but no charge column is printed. At 2.10 V "
               "h_dissolved (44.9 um) >> w (12.0 um). Text gives 44.5 um for 2.10 V (p. 9) and ~11 um for 1.90 V (p. 8)",
               EXACT],
              ["E_V_vs_KK", "h_dissolved_um", "w_layer_um", "w_layer_sd_um", "lambda_ligament_um", "lambda_ligament_sd_um"],
              [(1.75, 1.09, 0.81, 0.18, 0.29, 0.08), (1.90, 12.2, 10.9, 3.45, 0.95, 0.15),
               (2.10, 44.9, 12.0, 2.83, 8.99, 1.37)])
    write_csv("table3_ligament_vs_time_1p90V.csv",
              [TABLE_SRC_MAIN, "table: Table III (p. 12), ligament width vs time at +1.90 V vs K+/K (one sample, "
               "sequential holds, plan view)",
               "notes: 10 ks value (1.08 um) differs from Table II (0.95 um, different sample). Fig. 11 slope "
               "d log(lambda)/d log(t) = 0.41 +/- 0.14",
               EXACT],
              ["t_s", "lambda_ligament_um", "lambda_ligament_sd_um"],
              [(1000, 0.43, 0.11), (3000, 0.65, 0.12), (5000, 0.84, 0.14), (10000, 1.08, 0.26)])
    write_csv("tableS1_icp_ppm.csv",
              [TABLE_SRC_SI, "table: Table S1 (SI p. 7), ICP-MS of bulk FLiNaK (ppm by mass) as prepared and after "
               "10 ks holds of Ni20Cr at 600 C",
               "notes: 30 g salt per test (V ~15 cm^3). Salt holds only a few % of the passed charge (see "
               "PROVENANCE.md); use ratios rather than absolute values",
               EXACT],
              ["condition", "E_V_vs_KK", "Cr_ppm", "Ni_ppm"],
              [("as_prepared", "", 0.67, 2.42), ("hold_10ks", 1.75, 1.36, 2.59),
               ("hold_10ks", 1.90, 2.06, 40.8), ("hold_10ks", 2.10, 21.1, 104)])
    s2 = dict(Ag=0.0292, Al=0.0584, As=0.0876, B=0.146, Ba=0.146, Bi=0.146, Ca=0.292, Cd=0.292, Co=0.292, Cr=0.292,
              W=4.3, Ni=3.25, Pb=3.25, Re=3.25, Sb=3.25, Si=3.26, Sn=3.36, Te=3.54, Ti=3.54, Tl=3.80, V=4.12, Zr=6.32,
              Cs=0.292, Cu=0.292, Fe=0.292, Ga=0.526, Ge=0.584, In=0.818, Mg=0.993, Sr=6.757, Mo=2.955, Mn=1.86, Zn=5.00)
    write_csv("tableS2_supplier_impurities_ppm.csv",
              [TABLE_SRC_SI, "table: Table S2 (SI p. 7), weighted fractional elemental composition of LiF, NaF, KF "
               "(ppm) from the suppliers' certificates of analysis", EXACT],
              ["element", "ppm"], list(s2.items()))
    t = [1000 * k for k in range(1, 11)]
    s3 = [(0.879, 0.022, 0.759, 210, 210, 3.23), (0.843, 0.028, 0.688, 494, 494, 4.34), (0.875, 0.010, 0.736, 508, 508, 2.55),
          (0.892, 0.005, 0.825, 384, 384, 3.32), (0.855, 0.007, 0.811, 829, 829, 1.14), (0.878, 0.007, 0.816, 853, 853, 2.63),
          (0.877, 0.006, 0.816, 854, 854, 2.69), (0.892, 0.006, 0.815, 812, 812, 2.73), (0.890, 0.004, 0.821, 758, 758, 1.88),
          (0.891, 0.004, 0.821, 667, 667, 2.09)]
    hdr_eec = ("columns: t_s = hold time at which EIS was measured; R_e = electrolyte (HF intercept) resistance; "
               "CPE Q in S s^alpha cm^-2; R in ohm cm^2; R_ct = R1 (+ R2); chi2 = goodness of fit (as printed x1e-3)")
    write_csv("tableS3_eec_1p75V.csv",
              [TABLE_SRC_SI, "table: Table S3 (SI p. 7), EEC fit R_e + (CPE1 || R1) of EIS at +1.75 V vs K+/K "
               "(10 kHz-10 mHz, 20 mV)", hdr_eec, EXACT],
              ["t_s", "R_e_ohm_cm2", "CPE1_Q_S_s^a_cm-2", "CPE1_alpha", "R1_ohm_cm2", "R_ct_ohm_cm2", "chi2_x1e-3"],
              [(ti, *r) for ti, r in zip(t, s3)])
    N = None
    s4 = [(0.507, 0.242, 0.689, 18.5, 0.023, 0.712, 10.2, 28.7, 3.55), (0.533, 1.284, 1.000, 24.7, 0.025, 0.720, 22.9, 47.7, 2.98),
          (0.495, 0.024, 0.710, 19.2, N, N, N, 19.2, 3.09), (0.504, 0.274, 0.630, 35.9, 0.048, 0.688, 7.2, 43.1, 2.91),
          (0.519, 9.776, 1.000, 44.5, 0.041, 0.668, 20.6, 65.1, 2.07), (0.526, 0.055, 0.702, 13.9, 0.736, 0.895, 5.4, 19.3, 2.05),
          (0.526, 0.251, 0.726, 20.4, 0.161, 0.706, 6.4, 26.7, 1.89), (0.537, 0.610, 0.923, 13.9, 0.127, 0.658, 15.7, 29.6, 1.80),
          (0.535, 0.224, 0.905, 9.5, 0.121, 0.619, 8.9, 18.4, 2.29), (0.509, 1.753, 0.627, 19.3, 0.096, 0.707, 10.2, 29.6, 1.61)]
    s5 = [(0.806, 0.658, 0.603, 0.894, 5.207, 1.000, 1.57, 2.46, 2.98), (0.813, 0.875, 0.631, 2.137, N, N, N, 2.14, 2.28),
          (1.399, 0.347, 0.624, 2.489, 0.006, 0.799, 0.885, 3.37, 8.53), (2.980, 0.244, 1.000, 5.988, 0.032, 0.368, 10.3, 16.24, 1.14),
          (31.020, 0.053, 0.005, 0.425, 14.780, 0.601, 17.8, 18.21, 0.644), (14.990, 0.008, 0.470, 20.7, 0.144, 0.830, 15.1, 35.79, 0.053),
          (21.000, 0.007, 0.464, 21.2, 0.086, 0.814, 16.3, 37.53, 0.091), (23.250, 0.006, 0.479, 20.7, 0.060, 0.745, 14.4, 35.08, 0.292),
          (32.450, 0.016, 0.235, 28.7, 0.067, 0.829, 9.07, 37.73, 0.266), (39.840, 0.036, 0.493, 24.2, 0.006, 0.368, 8.15, 32.37, 0.587)]
    cols2 = ["t_s", "R_e_ohm_cm2", "CPE1_Q_S_s^a_cm-2", "CPE1_alpha", "R1_ohm_cm2", "CPE2_Q_S_s^a_cm-2", "CPE2_alpha",
             "R2_ohm_cm2", "R_ct_ohm_cm2", "chi2_x1e-3"]
    write_csv("tableS4_eec_1p90V.csv",
              [TABLE_SRC_SI, "table: Table S4 (SI p. 8), EEC fit R_e + (CPE1 || R1) + (CPE2 || R2) of EIS at +1.90 V vs K+/K",
               hdr_eec, "notes: 3000 s fitted with one time constant only (CPE2/R2 blank in the paper)", EXACT],
              cols2, [(ti, *r) for ti, r in zip(t, s4)])
    write_csv("tableS5_eec_2p10V.csv",
              [TABLE_SRC_SI, "table: Table S5 (SI p. 8), EEC fit R_e + (CPE1 || R1) + (CPE2 || R2) of EIS at +2.10 V vs K+/K",
               hdr_eec, "notes: 2000 s fitted with one time constant (CPE2/R2 blank). R_e rises from 0.8 to 15-40 ohm cm^2 "
               "after 4 ks. R_ct at 7-9 ks (37.53, 35.08, 37.73) differs from Table S6 (35.1, 35.8, 37.7): the paper's "
               "own inconsistency, not corrected here", EXACT],
              cols2, [(ti, *r) for ti, r in zip(t, s5)])
    s6 = {1.75: [210, 494, 508, 384, 829, 853, 854, 812, 758, 667],
          1.90: [28.7, 47.7, 19.2, 43.1, 65.1, 19.3, 26.7, 29.6, 18.4, 29.6],
          2.10: [2.5, 2.1, 3.4, 16.2, 18.2, 37.5, 35.1, 35.8, 37.7, 32.4]}
    # R_s per time from Tables S3-S5 (the same EIS fits)
    rs = {1.75: [r[0] for r in s3], 1.90: [r[0] for r in s4], 2.10: [r[0] for r in s5]}
    rct_eec = {1.75: [r[4] for r in s3], 1.90: [r[7] for r in s4], 2.10: [r[7] for r in s5]}
    rows = []
    for E in (1.75, 1.90, 2.10):
        for k, ti in enumerate(t):
            rows.append((E, ti, s6[E][k], rs[E][k], rct_eec[E][k]))
    write_csv("tableS6_rct_rs_vs_time.csv",
              [TABLE_SRC_SI, "table: Table S6 (SI p. 8) R_ct vs hold time per potential (same values as Fig. 13), with "
               "R_s = R_e and R_ct from the EEC tables S3-S5 for the same spectra",
               "columns: E in V vs K+/K; t_s = time of the EIS measurement; R_ct_tableS6 as printed in Table S6; "
               "R_s_ohm_cm2 = R_e of Tables S3/S4/S5; R_ct_eec = R_ct column of Tables S3/S4/S5",
               "notes: at 2.10 V, 7-9 ks, Table S6 (35.1, 35.8, 37.7) and Table S5 (37.53, 35.08, 37.73) disagree; "
               "both kept. Text states an 'order of magnitude decrease' of R_ct at 2.10 V, the tables show an increase",
               EXACT],
              ["E_V_vs_KK", "t_s", "R_ct_tableS6_ohm_cm2", "R_s_ohm_cm2", "R_ct_eec_table_ohm_cm2"], rows)


# ===========================================================================
def main():
    for key in IT_PANELS:
        do_it(key)
    do_s5()
    do_s7("a")
    do_s7("b")
    do_fig12()
    do_fig1b()
    do_fig1c()
    write_tables()
    print("\n==== summary ====")
    for k, v in SUMMARY.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
