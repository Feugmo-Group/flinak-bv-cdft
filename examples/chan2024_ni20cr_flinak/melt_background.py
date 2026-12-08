"""FLiNaK melt alone (Li+, Na+, K+, F-): electrode charge, differential capacitance and hysteresis (review point 3).

The sharp change of ln F near U = +0.33 V at eps = 2 belongs to the four-ion melt, not to the trace ions. For each
variant the potential is stepped from -Umax to +Umax and back; a difference between the two sweeps is hysteresis.
Variants: base (White Bear + nonlocal MSA), equal (all four melt ions 0.22 nm), local (local MSA instead of nonlocal).

  python melt_background.py --eps 2 --variant base
"""

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

import equinox as eqx  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from ionax.bvddft import geometric_grid, units  # noqa: E402
from ionax.bvddft.kinetics import FirstOrder  # noqa: E402
from ionax.bvddft.steady import SteadyModel, solve_steady, warm_of  # noqa: E402
from ionax.bvddft.systems import load_electrolyte  # noqa: E402

MELT = ["Li+", "Na+", "K+", "F-"]
SAVE_U = (0.0, 0.2, 0.3, 0.4, 0.5, 1.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eps", type=float, default=2.0)
    ap.add_argument("--variant", choices=["base", "equal", "local"], default="base")
    ap.add_argument("--Umax", type=float, default=1.0)
    ap.add_argument("--dU", type=float, default=0.02)
    ap.add_argument("--dz", type=float, default=0.0025)
    ap.add_argument("--Ulo", type=float, default=None, help="fine window: sweep Ulo -> Uhi -> Ulo only")
    ap.add_argument("--Uhi", type=float, default=None)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=str(ROOT / "results/bvddft/chan2024/inner"))
    a = ap.parse_args()
    el = load_electrolyte(ROOT / "configs/system/flinak_ni20cr.yaml", eps_r=a.eps, species=MELT)
    if a.variant == "equal":
        el = eqx.tree_at(lambda x: x.sigma, el, jnp.full_like(el.sigma, 0.22))
    g = geometric_grid(1000.0, dz_fine=a.dz, z_fine=2.0, growth=1.1, sigma_max=float(np.max(np.asarray(el.sigma))))
    closure = dict(fmt="whitebear", use_msa=True, msa="local" if a.variant == "local" else "nonlocal")
    model = SteadyModel.build(el, g, reacting=0, dmu_clip=(-500.0, 500.0), rho_cap=1e4, **closure)
    law = FirstOrder(k=jnp.asarray(0.0), rho0=jnp.asarray(0.0))

    def step(U, w):
        s = solve_steady(model, float(U), law, warm=w, tol=1e-7, max_iter=20000, method="hybrid")
        q = -float(jnp.sum(g.w * jnp.sum(el.Z[:, None] * s.rho, axis=0))) * units.QE * 1e18   # C/m^2
        return s, q

    # walk from 0 to -Umax, then up to +Umax, then back down to -Umax
    lo = -a.Umax if a.Ulo is None else a.Ulo
    hi = a.Umax if a.Uhi is None else a.Uhi
    lead_step = a.dU if a.Ulo is None else 0.02
    path = [("lead", u) for u in np.arange(0.0, lo, -lead_step if lo < 0 else lead_step)]
    path += [("up", u) for u in np.arange(lo, hi + 1e-12, a.dU)]
    path += [("down", u) for u in np.arange(hi, lo - 1e-12, -a.dU)]
    out = {"up": [], "down": []}
    prof = {}
    w = None
    for branch, U in path:
        s, q = step(U, w)
        w = warm_of(s)
        if branch in out:
            out[branch].append((round(float(U), 6), q, bool(s.converged)))
            for u0 in SAVE_U:
                if abs(U - u0) < 1e-9:
                    prof[f"{branch}_{u0:g}"] = {"z_nm": np.asarray(g.z).tolist(),
                                                "rho": {n: np.asarray(s.rho[i]).tolist() for i, n in enumerate(el.names)}}
    out_dir = Path(a.out)
    json.dump({"eps": a.eps, "variant": a.variant, "sweeps": out, "names": list(el.names)},
              open(out_dir / f"melt_background_eps{a.eps:g}_{a.variant}{a.tag}.json", "w"))
    json.dump(prof, open(out_dir / f"melt_background_profiles_eps{a.eps:g}_{a.variant}{a.tag}.json", "w"))
    up = {u: q for u, q, c in out["up"]}
    dn = {u: q for u, q, c in out["down"]}
    common = sorted(set(up) & set(dn))
    gap = max(abs(up[u] - dn[u]) for u in common)
    Us = np.array(sorted(up)); Q = np.array([up[u] for u in Us]); C = np.gradient(Q, Us)
    print(f"eps={a.eps} {a.variant}: max |q_up - q_down| = {gap:.4f} C/m2; "
          f"max C_d = {C.max():.3f} F/m2 at U = {Us[C.argmax()]:+.2f} V; converged {sum(c for *_, c in out['up'])}/{len(out['up'])}")


if __name__ == "__main__":
    main()
