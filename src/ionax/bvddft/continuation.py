"""Parameter sweeps for the steady solver.

``ladder`` walks a sequence of electrode potentials with warm starts inside one
compiled lax.scan (the polarization-curve pattern of Liu 2020). ``batch``
vmaps a ladder over independent rate laws, e.g. several k values, which is where
a GPU pays off for 1D problems.
"""

import equinox as eqx
import jax
import jax.numpy as jnp

from ionax.bvddft.steady import SteadyModel, _solve_steady


@eqx.filter_jit
def ladder(model: SteadyModel, U_seq, law, eta_seq=None, warm=None, tol=5e-4, max_iter=3000,
           method="picard"):
    """Solve at each U in U_seq (warm-starting from the previous point).

    Returns a SteadyState whose fields carry a leading axis len(U_seq).
    eta_seq: overpotentials passed to the rate law (default zeros).
    warm: (dmu, lnu, psi) for the first point; default is a cold start at U_seq[0].
    """
    U_seq = jnp.asarray(U_seq, dtype=jnp.float64)
    eta_seq = jnp.zeros_like(U_seq) if eta_seq is None else jnp.asarray(eta_seq, jnp.float64)
    warm = model.cold_start(U_seq[0]) if warm is None else warm
    tol = jnp.asarray(tol, jnp.float64)
    max_iter = jnp.asarray(max_iter, jnp.int32)

    def step(w, x):
        U, eta = x
        s = _solve_steady(model, U, law, eta, w, tol, max_iter, None, method)
        return (s.dmu, s.lnu, s.psi), s

    _, states = jax.lax.scan(step, warm, (U_seq, eta_seq))
    return states


def batch(model: SteadyModel, U_seq, laws, **kw):
    """vmap ``ladder`` over a batch of rate laws (a pytree with a leading axis)."""
    return jax.vmap(lambda law: ladder(model, U_seq, law, **kw))(laws)
