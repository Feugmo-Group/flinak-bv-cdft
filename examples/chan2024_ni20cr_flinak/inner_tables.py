"""Frumkin factors of Cr2+, Cr3+, Ni2+ in the FLiNaK double layer (plan P2.4 / G2a).

F_i(U) = <rho_i>_zone / rho_i,bulk against the electrode-to-bulk potential drop U,
for three closures on the same 7-ion primitive model (configs/system/flinak_ni20cr.yaml):
  pb    point ions + Stern gap (the steady PNP limit)
  fmt   White Bear hard spheres, no correlations
  ddft  White Bear + nonlocal MSA (Frischknecht 2014; validated in P2.3)

  python examples/chan2024_ni20cr_flinak/inner_tables.py --eps 2

Sensitivity scans of the species model (second referee report, major 2). --set overrides the charge and/or
diameter of a species of the system YAML (written to a temporary copy; the bulk F- is re-neutralized),
--Delta narrows the reaction zone (0.01 nm approximates the contact plane z = sigma/2, which the
default zone [sigma/2, 3 sigma/2] averages over), and --eps takes any value (e.g. 3.5):

  python examples/chan2024_ni20cr_flinak/inner_tables.py --eps 2 --config configs/system/flinak_ni20cr_complex.yaml \
      --ramp 12 --dU 0.1 --Umax 1.5 --closures ddft --tag _complex_z2 --set "CrF6(3-):Z=-2"
  python examples/chan2024_ni20cr_flinak/inner_tables.py --eps 2 --config configs/system/flinak_ni20cr_complex.yaml \
      --ramp 12 --dU 0.1 --Umax 1.5 --closures ddft --tag _complex_s0.55 --set "CrF6(3-):sigma=0.55"
  python examples/chan2024_ni20cr_flinak/inner_tables.py --eps 2 --config configs/system/flinak_ni20cr_complex.yaml \
      --ramp 12 --dU 0.1 --Umax 1.5 --closures ddft --tag _complex_contact --Delta 0.01
"""

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import equinox as eqx  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import matplotlib  # noqa: E402
import numpy as np  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ionax.bvddft import geometric_grid  # noqa: E402
from ionax.bvddft.inner import frumkin_table  # noqa: E402
from ionax.bvddft.kinetics import FirstOrder  # noqa: E402
from ionax.bvddft.steady import SteadyModel, solve_steady, warm_of  # noqa: E402
from ionax.bvddft.systems import load_electrolyte  # noqa: E402

CLOSURES = {
    "pb": dict(fmt="none", use_msa=False),
    "fmt": dict(fmt="whitebear", use_msa=False),
    "ddft": dict(fmt="whitebear", use_msa=True, msa="nonlocal"),
}
TRACES = ("Cr2+", "Cr3+", "Ni2+")


def size_ramp(el, g, model, reacting, closure, n):
    """Warm state at U = 0 and full trace size, reached by growing the diameters of species 4.. from 0.16 nm.

    The fixed-point iteration diverges from a cold start for 0.65 nm complexes; following the branch
    from small spheres converges at every step. Returns (dmu, lnu, psi) for ``model``."""
    sig = np.asarray(el.sigma)
    s0 = sig.copy()
    s0[4:] = 0.16
    law = FirstOrder(k=jnp.asarray(0.0), rho0=jnp.asarray(0.0))
    w = None
    for f in np.linspace(0.0, 1.0, n + 1):
        e = eqx.tree_at(lambda x: x.sigma, el, jnp.asarray(s0 + f * (sig - s0)))
        m = SteadyModel.build(e, g, reacting=el.names.index(reacting), dmu_clip=(-500.0, 500.0),
                              rho_cap=1e4, **closure)
        s = solve_steady(m, 0.0, law, warm=w, tol=1e-7, max_iter=4000, method="hybrid")
        if not bool(s.converged):
            raise RuntimeError(f"size ramp stalled at fraction {f:.3f}")
        w = warm_of(s)
    return w


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eps", type=float, default=2.0)
    ap.add_argument("--Umax", type=float, default=1.0)
    ap.add_argument("--dU", type=float, default=0.05)
    ap.add_argument("--dz", type=float, default=0.0025, help="<= 0.0025 nm for converged Cr3+ tables (plan P2.4a)")
    ap.add_argument("--closures", nargs="+", default=list(CLOSURES))
    ap.add_argument("--plane", choices=["contact", "outer"], default="contact",
                    help="outer: reaction zone offset by sigma_F- (first solvation shell)")
    ap.add_argument("--config", default="configs/system/flinak_ni20cr.yaml",
                    help="system YAML; configs/system/flinak_ni20cr_complex.yaml uses fluoro-complex traces")
    ap.add_argument("--traces", nargs="+", default=list(TRACES), help="three trace species to plot")
    ap.add_argument("--reacting", default="Cr3+")
    ap.add_argument("--ramp", type=int, default=0,
                    help="steps of a size continuation of the trace species (index >= 4) from 0.16 nm at U = 0; "
                         "needed for fluoro-complexes, where a cold start diverges")
    ap.add_argument("--set", action="append", default=[],
                    help='override a species, e.g. "CrF6(3-):Z=-2,sigma=0.55" (repeatable)')
    ap.add_argument("--Delta", type=float, default=None,
                    help="width (nm) of the reaction zone; default one ion diameter. A thin zone (0.05) gives the "
                         "value at contact")
    ap.add_argument("--tag", default="", help="suffix for output file names")
    ap.add_argument("--out", default=str(ROOT / "results" / "bvddft" / "chan2024" / "inner"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    cfg_path = ROOT / a.config
    if a.set:
        from omegaconf import OmegaConf
        cfg = OmegaConf.load(cfg_path)
        for item in a.set:
            name, rest = item.split(":", 1)
            for kv in rest.split(","):
                k, v = kv.split("=")
                cfg.species[name][{"Z": "Z", "sigma": "sigma_nm"}[k]] = float(v)
        cfg_path = out / f"_config{a.tag}.yaml"
        OmegaConf.save(cfg, cfg_path)
    el = load_electrolyte(cfg_path, eps_r=a.eps)
    g = geometric_grid(1000.0, dz_fine=a.dz, z_fine=2.0, growth=1.1,
                       sigma_max=float(np.max(np.asarray(el.sigma))))
    print(f"FLiNaK eps={a.eps}: lB={float(el.lB):.2f} nm, N={g.N}, species={el.names}")
    tables = {}
    for name in a.closures:
        t0 = time.time()
        m = SteadyModel.build(el, g, reacting=el.names.index(a.reacting), dmu_clip=(-500.0, 500.0),
                              rho_cap=1e4, **CLOSURES[name])
        offset = 0.0 if a.plane == "contact" else float(el.sigma[el.names.index("F-")])
        warm0 = None
        if a.ramp:
            warm0 = size_ramp(el, g, m, a.reacting, CLOSURES[name], a.ramp)
        t = frumkin_table(m, a.Umax, a.dU, Delta=a.Delta, offset=offset, warm0=warm0)
        tables[name] = t
        idx = [el.names.index(s) for s in a.traces]
        i0 = np.argmin(np.abs(t.U))
        print(f"  {name:5s}: {t.converged.sum()}/{len(t.U)} converged, {time.time() - t0:.0f} s; "
              + ", ".join(f"ln F({s}) at U=0: {t.ln_F[i0, j]:+.2f}" for s, j in zip(a.traces, idx)))
        suffix = ("" if a.plane == "contact" else "_outer") + a.tag
        np.savez(out / f"frumkin_{name}_eps{a.eps:g}{suffix}.npz", U=t.U, F=t.F, sigma=t.sigma,
                 phi_rp=t.phi_rp, dmu_rp=t.dmu_rp, converged=t.converged,
                 names=np.array(t.names), dz=a.dz, plane=a.plane)

    fig, axes = plt.subplots(1, 4, figsize=(17, 4))
    for name, t in tables.items():
        for ax, s in zip(axes, a.traces):
            ax.plot(t.U, t.ln_F[:, el.names.index(s)], label=name)
        axes[3].plot(t.U, t.sigma, label=name)
    for ax, s in zip(axes, a.traces):
        ax.set_title(f"{s}: ln F(U)"); ax.set_xlabel("U = phi(0) - phi_bulk (V)"); ax.grid(alpha=.3)
    axes[3].set_title("electrode charge (C/m$^2$)"); axes[3].set_xlabel("U (V)"); axes[3].grid(alpha=.3)
    axes[0].legend()
    fig.suptitle(f"FLiNaK + traces, 873 K, eps = {a.eps:g}")
    fig.tight_layout(); fig.savefig(out / f"frumkin_eps{a.eps:g}{'' if a.plane == 'contact' else '_outer'}{a.tag}.png", dpi=140)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
