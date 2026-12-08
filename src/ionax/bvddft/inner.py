"""Inner (double-layer) solution for the inner/outer BV-DDFT model (plan P2.4).

The EDL relaxes in ~ns, so over the 1-1e4 s of a potentiostatic hold it is at
equilibrium with the melt just outside it. For each ion i and electrode-to-bulk
potential drop U, the *Frumkin factor*

    F_i(U) = <rho_i>_zone / rho_i,bulk,   zone: sigma_i/2 <= z <= sigma_i/2 + Delta_i,

converts the outer (just-outside-the-EDL) concentration into the reaction-zone
concentration used by the Butler-Volmer law, as in the steady model (Liu 2020).
Tables are computed with the steady solver at k = 0 along warm-started ladders
from U = 0, for any closure: fmt="none" + use_msa=False is Poisson-Boltzmann with
a Stern gap (the PNP limit); fmt="whitebear" + msa="nonlocal" is the DDFT closure
validated in P2.3.
"""

from typing import NamedTuple

import jax.numpy as jnp
import numpy as np

from ionax.bvddft.kinetics import FirstOrder
from ionax.bvddft.slotboom1d import ReactionZone
from ionax.bvddft.steady import SteadyModel, solve_steady, warm_of
from ionax.bvddft import units


class FrumkinTable(NamedTuple):
    U: np.ndarray          # (P,) electrode - bulk potential drop [V]
    F: np.ndarray          # (P, S) zone-averaged rho_i / rho_i,bulk
    ln_F: np.ndarray       # (P, S)
    phi_rp: np.ndarray     # (P, S) potential at species i's reaction zone vs bulk [V] (zone average)
    dmu_rp: np.ndarray     # (P, S) effective excess mu at the zone [kT]: -ln F - Z psi_rp
    sigma: np.ndarray      # (P,) electrode charge [C/m^2]
    converged: np.ndarray  # (P,)
    names: tuple


def frumkin_table(model: SteadyModel, U_max, dU, method="hybrid", tol=1e-7, max_iter=20000,
                  Delta=None, offset=0.0, warm0=None):
    """F_i(U) for U in [-U_max, U_max]; Delta: zone width (default sigma_i per ion);
    warm0: starting state (dmu, lnu, psi) for the U = 0 solve, e.g. from a size continuation;
    offset: distance of the zone start beyond contact (sigma_i/2), e.g. sigma_F- for the
    first-shell ("outer") reaction plane."""
    el, g = model.el, model.grid
    sig = np.asarray(el.sigma)
    zones = [ReactionZone(float(sig[i]), g, None if Delta is None else Delta, offset)
             for i in range(el.n_species)]
    law = FirstOrder(k=jnp.asarray(0.0), rho0=jnp.asarray(0.0))
    rows = {}
    for sgn in (+1, -1):
        w = warm0
        for U in np.arange(0.0, U_max + 1e-12, dU) * sgn:
            s = solve_steady(model, float(U), law, warm=w, tol=tol, max_iter=max_iter,
                             method=method)
            w = warm_of(s)
            F = [float(zones[i].average(s.rho[i]) / el.rho_b[i]) for i in range(el.n_species)]
            psi = [float(zones[i].average(s.psi) / zones[i].average(jnp.ones_like(s.psi)))
                   for i in range(el.n_species)]
            q = -float(jnp.sum(g.w * jnp.sum(el.Z[:, None] * s.rho, axis=0))) * units.QE * 1e18
            rows[round(float(U), 9)] = (F, psi, q, bool(s.converged))
    U = np.array(sorted(rows))
    F = np.array([rows[u][0] for u in U])
    psi = np.array([rows[u][1] for u in U])
    lnF = np.log(np.maximum(F, 1e-300))
    VT = float(el.VT)
    return FrumkinTable(U=U, F=F, ln_F=lnF, phi_rp=psi * VT,
                        dmu_rp=-lnF - np.asarray(el.Z)[None, :] * psi,
                        sigma=np.array([rows[u][2] for u in U]),
                        converged=np.array([rows[u][3] for u in U]), names=el.names)
