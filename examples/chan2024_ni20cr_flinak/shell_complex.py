"""Fluoro-complexes with the charge on a shell instead of at the centre (three-referee revision, referee 2 major 5).

The complex model of the paper puts the charge of [CrF4]2-, [CrF6]3- and [NiF4]2- at the centre of a hard sphere of
diameter sigma (0.65-0.67 nm). Here the same converged cDFT states are post-processed with the charge spread
uniformly over the sphere surface (radius R = sigma/2, roughly where the F- ligands sit). For a planar potential
psi(z) a uniformly charged spherical shell sees the average of psi over [z - R, z + R] (equal area per dz), with
psi = psi(0) inside the metal. The trace ions are at infinite dilution, so the melt profiles do not change and the
shell density is rho_b exp(-dmu_i(z) - Z_i psi_shell(z)), with dmu_i the excess chemical potential of the central-
charge model (hard sphere + MSA). Output: a Frumkin table in the format of inner_tables.py, tag _complex_shell.

  python examples/chan2024_ni20cr_flinak/shell_complex.py --eps 5
"""
import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from inner_tables import CLOSURES, size_ramp  # noqa: E402
from ionax.bvddft import geometric_grid, units  # noqa: E402
from ionax.bvddft.kinetics import FirstOrder  # noqa: E402
from ionax.bvddft.steady import SteadyModel, solve_steady, warm_of  # noqa: E402
from ionax.bvddft.systems import load_electrolyte  # noqa: E402


def shell_avg(z, psi, R):
    """Average of psi over [z - R, z + R] (psi = psi(0) for z' < 0), on the nonuniform grid z."""
    zf = np.linspace(-R, z.max(), int((z.max() + R) / 0.001) + 1) if z.max() < 5 else None
    zz = np.concatenate([np.linspace(-R, 0, 200, endpoint=False), z])
    pp = np.concatenate([np.full(200, psi[0]), psi])
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (pp[1:] + pp[:-1]) * np.diff(zz))])
    I = lambda x: np.interp(x, zz, cum)
    out = (I(np.minimum(z + R, zz[-1])) - I(z - R)) / (2 * R)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eps", type=float, default=5.0)
    ap.add_argument("--Umax", type=float, default=1.5)
    ap.add_argument("--dU", type=float, default=0.1)
    ap.add_argument("--dz", type=float, default=0.0025)
    ap.add_argument("--ramp", type=int, default=12)
    ap.add_argument("--out", default=str(ROOT / "results/bvddft/chan2024/inner"))
    a = ap.parse_args()
    el = load_electrolyte(ROOT / "configs/system/flinak_ni20cr_complex.yaml", eps_r=a.eps)
    g = geometric_grid(1000.0, dz_fine=a.dz, z_fine=2.0, growth=1.1, sigma_max=float(np.max(np.asarray(el.sigma))))
    cl = CLOSURES["ddft"]
    m = SteadyModel.build(el, g, reacting=el.names.index("CrF6(3-)"), dmu_clip=(-500.0, 500.0), rho_cap=1e4, **cl)
    warm0 = size_ramp(el, g, m, "CrF6(3-)", cl, a.ramp)
    law = FirstOrder(k=jnp.asarray(0.0), rho0=jnp.asarray(0.0))
    z = np.asarray(g.z)
    sig, Z, rb = np.asarray(el.sigma), np.asarray(el.Z), np.asarray(el.rho_b)
    traces = [i for i in range(len(el.names)) if i >= 4]
    rows = {}
    for sgn in (+1, -1):
        w = warm0
        for U in np.arange(0.0, a.Umax + 1e-12, a.dU) * sgn:
            s = solve_steady(m, float(U), law, warm=w, tol=1e-7, max_iter=20000, method="hybrid")
            w = warm_of(s)
            psi, rho = np.asarray(s.psi), np.asarray(s.rho)
            F, phi = np.ones(len(el.names)), np.zeros(len(el.names))
            for i in traces:
                R = 0.5 * sig[i]
                inside = (z >= R - 1e-12) & (rho[i] > 0)
                dmu = np.where(inside, -np.log(np.where(inside, rho[i], 1.0) / rb[i]) - Z[i] * psi, 0.0)
                ps = shell_avg(z, psi, R)
                rs = np.where(inside, rb[i] * np.exp(-dmu - Z[i] * ps), 0.0)
                zone = (z >= R - 1e-12) & (z <= R + sig[i] + 1e-12)
                wz = np.gradient(z) * zone
                F[i] = float(np.sum(wz * rs) / np.sum(wz) / rb[i])
                phi[i] = float(np.sum(wz * ps) / np.sum(wz)) * float(el.VT)
            q = -float(jnp.sum(g.w * jnp.sum(el.Z[:, None] * s.rho, axis=0))) * units.QE * 1e18
            rows[round(float(U), 9)] = (F, phi, q, bool(s.converged))
            print(f"U={U:+.2f} conv={bool(s.converged)} " + " ".join(
                f"{el.names[i]} lnF={np.log(F[i]):+.3f} phi={phi[i]:+.4f}" for i in traces), flush=True)
    U = np.array(sorted(rows))
    F = np.array([rows[u][0] for u in U]); phi = np.array([rows[u][1] for u in U])
    lnF = np.log(np.maximum(F, 1e-300))
    np.savez(Path(a.out) / f"frumkin_ddft_eps{a.eps:g}_complex_shell.npz", U=U, F=F, phi_rp=phi,
             dmu_rp=-lnF - Z[None, :] * phi / float(el.VT), sigma=np.array([rows[u][2] for u in U]),
             converged=np.array([rows[u][3] for u in U]), names=np.array(el.names), dz=a.dz, plane="contact")


if __name__ == "__main__":
    main()
