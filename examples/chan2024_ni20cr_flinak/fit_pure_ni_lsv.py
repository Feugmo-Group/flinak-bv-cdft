"""Pure-Ni 1 mV/s polarization in FLiNaK at 600 C: independent Ni kinetics (plan P2.6b).

Data: Chan et al. 2024 Fig. 1b, blue curve (data/chan2024/fig1b_lsv_Ni_*.csv,
digitised with provenance). E_corr = 1.97 V vs K+/K; the cathodic branch is a
plateau of ~2.5e-4 A/cm2 (a transport-limited impurity reduction); the anodic
branch rises to a peak of ~0.05 A/cm2 at 2.52 V and collapses (NiF2 film).

Model (ionax.bvddft, same cell as the Ni20Cr holds, no double layer):
  * Ni -> Ni2+ + 2e-, concentration form, metal activity 1, with the NiF2
    solubility cap (Reaction.log10_csat) and outer diffusion of Ni2+ from its
    bulk trace concentration (8.4e-8 mol/cm3, Chan 2024 Table S1);
  * cathodic background: Tafel in series with a limiting current;
  * iR drop R_s = 1 ohm cm2 (as in the Ni20Cr cell), bracketed potential solve.
Fitted up to 2.45 V (before the film peak), branch-wise log10|i| residuals,
points within 15 mV of E_corr left out. Prior on E0_Ni: 2.01 +/- 0.10 V.

The fitted Ni parameters are written to results/.../pure_ni_lsv/fit_pure_ni.json
for use in the Ni20Cr fit (fit_ni20cr.py --ni-from-pure), which keeps the
+1.90 V hold blind.

  python examples/chan2024_ni20cr_flinak/fit_pure_ni_lsv.py [--maxiter 60]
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
from ionax.bvddft.outer1d import OuterModel, outer_grid  # noqa: E402

VT = 1.380649e-23 * 873.15 / 1.602176634e-19
D24 = HERE / "data/chan2024"
E_START, RATE, E_FIT_MAX, GAP = 1.55, 1e-3, 2.45, 0.015
NAMES = ["log10_kNi", "alphaNi", "E0_Ni", "log10_csatNi", "log10_ic0", "b_c", "log10_ilim"]
X0 = np.array([-8.0, 0.0, 2.01, -2.0, -4.0, 0.0, np.log10(2.5e-4)])
E_C = 1.90


def read(branch):
    L = [ln for ln in open(D24 / f"fig1b_lsv_Ni_{branch}.csv") if not ln.startswith("#")][1:]
    a = np.array([[float(v) for v in ln.split(",")] for ln in L if ln.strip()])
    a = a[a[:, 2] == 0]
    return a[:, 0], a[:, 1]


def ecorr():
    Ea, _ = read("anodic")
    Ec, _ = read("cathodic")
    return 0.5 * (Ea.min() + Ec.max())


def params(x):
    p = dict(zip(NAMES, x))
    p["alpha_phys"] = 0.05 + 0.9 * jax.nn.sigmoid(4.0 * p["alphaNi"] - 2.0)   # same map as fit_ni20cr
    p["b_c_phys"] = 0.01 + jax.nn.softplus(p["b_c"])
    return p


def build(x):
    p = params(x)
    rx = (Reaction(ox=0, red=-1, n=2.0, E0=p["E0_Ni"], log10_k0=p["log10_kNi"], alpha=p["alpha_phys"],
                   log10_csat=p["log10_csatNi"]),)
    outer = OuterModel(grid=outer_grid(1.0, 1e-5, 1.12), D=jnp.array([1e-5]), c_bulk=jnp.array([8.4e-8]))
    bg = Background(log10_ic0=p["log10_ic0"], E_c=jnp.asarray(E_C), b_c=p["b_c_phys"], log10_ilim=p["log10_ilim"])
    return Cell1D(outer=outer, electrode=Electrode(reactions=rx, Z=jnp.array([2.0]), VT=VT, form="concentration"),
                  edl=InnerEDL.none(1), background=bg, R_s=jnp.asarray(1.0), E_bisect_steps=32, E_newton_iters=2)


def simulate(x, E_end=E_FIT_MAX, n=500):
    t_end = (E_end - E_START) / RATE
    res = build(x).simulate(Sweep(jnp.asarray(E_START), jnp.asarray(RATE)), t_end, jnp.linspace(0.0, t_end, n),
                            rtol=1e-5, atol=1e-8, throw=False, adjoint=diffrax.ForwardMode())
    return res.E_app, res.i


def fit_points():
    Ec = ecorr()
    Ea, ia = read("anodic")
    Eb, ib = read("cathodic")
    ka = (Ea > Ec + GAP) & (Ea <= E_FIT_MAX)
    kc = Eb < Ec - GAP
    return (Ea[ka], ia[ka]), (Eb[kc], ib[kc])


def residuals(x):
    Em, im = simulate(x)
    (Ea, ia), (Eb, ib) = fit_points()
    ra = jnp.log10(jnp.maximum(jnp.interp(Ea, Em, im), 1e-12)) - np.log10(ia)
    rc = jnp.log10(jnp.maximum(-jnp.interp(Eb, Em, im), 1e-12)) - np.log10(ib)
    return ra, rc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--maxiter", type=int, default=60)
    a = ap.parse_args()
    out = ROOT / "results/bvddft/chan2024/pure_ni_lsv"
    out.mkdir(parents=True, exist_ok=True)

    def res(x, _):
        ra, rc = residuals(x)
        prior = jnp.atleast_1d((x[NAMES.index("E0_Ni")] - 2.01) / 0.10)
        return jnp.concatenate([ra, rc, prior])

    t0 = time.time()
    sol = optx.least_squares(res, optx.LevenbergMarquardt(rtol=1e-8, atol=1e-8), jnp.asarray(X0),
                             max_steps=a.maxiter, throw=False)
    x = sol.value
    ra, rc = residuals(x)
    p = {k: float(v) for k, v in params(x).items()}
    p["tafel_mV_dec_Ni"] = float(VT * np.log(10) / (2 * (1 - p["alpha_phys"])) * 1e3)
    Em, im = simulate(x, E_end=2.6, n=700)
    Em, im = np.asarray(Em), np.asarray(im)
    cross = np.where(np.diff(np.sign(im)) != 0)[0]
    summary = {"params": p, "x": [float(v) for v in x],
               "rms_anodic": float(np.sqrt(np.mean(np.asarray(ra) ** 2))),
               "rms_cathodic": float(np.sqrt(np.mean(np.asarray(rc) ** 2))),
               "E_corr_model_V": float(Em[cross[0]]) if len(cross) else None, "E_corr_data_V": float(ecorr()),
               "time_s": time.time() - t0}
    print(f"pure Ni fit ({summary['time_s']:.0f} s): RMS anodic {summary['rms_anodic']:.3f} / cathodic "
          f"{summary['rms_cathodic']:.3f} dec; E_corr {summary['E_corr_model_V']} vs {summary['E_corr_data_V']:.3f} V",
          flush=True)
    print("  " + ", ".join(f"{k}={v:.4g}" for k, v in p.items()), flush=True)
    with open(out / "fit_pure_ni.json", "w") as f:
        json.dump(summary, f, indent=2)
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    Ea, ia = read("anodic"); Eb, ib = read("cathodic")
    ax.semilogx(ia, Ea, "o", ms=2.5, color="#52514e", label="Chan 2024 Fig. 1b, pure Ni")
    ax.semilogx(ib, Eb, "o", ms=2.5, color="#52514e")
    ax.semilogx(np.abs(im), Em, "-", color="#2a78d6", lw=1.8, label="model (fit up to 2.45 V)")
    ax.axhline(E_FIT_MAX, color="#52514e", ls=":", lw=0.8)
    ax.set_xlabel("|i| (A cm⁻²)"); ax.set_ylabel("E (V vs K⁺/K)"); ax.set_ylim(1.5, 2.65); ax.set_xlim(1e-6, 1)
    ax.legend(fontsize=7, loc="upper left")
    ax.set_title(f"pure Ni, 1 mV/s: RMS {summary['rms_anodic']:.2f}/{summary['rms_cathodic']:.2f} dec (an/cat)", fontsize=8)
    fig.tight_layout(); fig.savefig(out / "fit_pure_ni.png", dpi=140)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
