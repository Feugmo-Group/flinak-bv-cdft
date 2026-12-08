"""Exact derivatives of the steady state by implicit differentiation (plan P1.6b).

The steady solver iterates x -> G(x; theta) with x = (dmu, ln u) until
x* = G(x*; theta). Differentiating through the iterations is wasteful and,
because of the nested while_loops, reverse mode cannot pass through them.
The implicit function theorem gives the tangent directly:

    (I - dG/dx) dx* = dG/dtheta . dtheta,

solved matrix-free (GMRES) with forward-mode products of G. The outputs
(psi, rho, J, i, ...) are then the tangent of one final consistent pass.

This is a forward-mode rule (jax.jvp / jax.jacfwd); that fits the use case of
few parameters (k, rho0, D, sizes...) against many outputs. Reverse mode is not
supported because the Newton-Poisson while_loop inside G is not transposable.
"""

import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx

from ionax.bvddft import units
from ionax.bvddft.steady import SteadyState, solve_steady


def _map(model, U, law, eta, x, psi):
    """One undamped pass of the fixed-point map; returns (G(x), psi)."""
    el = model.el
    S, N = model.el.n_species, model.grid.N
    dmu, lnu = x[:S * N].reshape(S, N), x[S * N:]
    psi = model._psi(psi, dmu, lnu, U / el.VT)
    A = model._response(psi, dmu)
    lnu_new, _, _ = model._slotboom(A, law, eta)
    rho = model._densities(psi, dmu, lnu, A)
    dmu_new = model.functional(rho, el, model.grid)
    return jnp.concatenate([dmu_new.ravel(), lnu_new]), psi


def _final(model, U, law, eta, x, psi):
    el = model.el
    S, N = model.el.n_species, model.grid.N
    dmu, lnu = x[:S * N].reshape(S, N), x[S * N:]
    psi = model._psi(psi, dmu, lnu, U / el.VT)
    A = model._response(psi, dmu)
    lnu, J, rho_CG = model._slotboom(A, law, eta)
    rho = model._densities(psi, dmu, lnu, A)
    return psi, rho, lnu, J, units.flux_to_A_cm2(J, model.n_elec), rho_CG


@eqx.filter_custom_jvp
def _fixed_point(params, x_star, psi_star):
    """Identity on the converged fixed point; its JVP carries the implicit tangent."""
    return x_star


@_fixed_point.def_jvp
def _fixed_point_jvp(primals, tangents):
    params, x_star, psi_star = primals
    t_params, _, _ = tangents
    model, U, law, eta = params

    # dG/dtheta . dtheta, differentiating only the floating-point leaves
    diff, static = eqx.partition(params, eqx.is_inexact_array)
    t_src = eqx.filter(t_params, eqx.is_inexact_array) if t_params is not None else None

    def fill(p, t):
        if p is None:
            return None
        return jnp.zeros_like(p) if t is None else t

    t_diff = (jax.tree_util.tree_map(lambda p: None if p is None else jnp.zeros_like(p), diff,
                                     is_leaf=lambda v: v is None)
              if t_src is None else
              jax.tree_util.tree_map(fill, diff, t_src, is_leaf=lambda v: v is None))

    def G_theta(d):
        m, u, lw, e = eqx.combine(d, static)
        return _map(m, u, lw, e, x_star, psi_star)[0]

    _, b = jax.jvp(G_theta, (diff,), (t_diff,))

    def matvec(v):
        _, jv = jax.jvp(lambda xx: _map(model, U, law, eta, xx, psi_star)[0], (x_star,), (v,))
        return v - jv

    op = lx.FunctionLinearOperator(matvec, jax.ShapeDtypeStruct(x_star.shape, x_star.dtype))
    dx = lx.linear_solve(op, b, lx.GMRES(rtol=1e-10, atol=1e-12, restart=60, max_steps=600)).value
    return x_star, dx


def solve_steady_diff(model, U, law, eta=0.0, warm=None, tol=1e-9, max_iter=50000,
                      method="picard"):
    """solve_steady with exact forward-mode derivatives (jax.jvp / jax.jacfwd).

    The primal is converged tightly (tol) with any method; the tangent comes
    from the implicit function theorem and does not depend on the iteration path.
    """
    U = jnp.asarray(U, dtype=jnp.float64)
    eta = jnp.asarray(eta, dtype=jnp.float64)
    s = solve_steady(jax.lax.stop_gradient(model), jax.lax.stop_gradient(U),
                     jax.lax.stop_gradient(law), jax.lax.stop_gradient(eta), warm=warm,
                     tol=tol, max_iter=max_iter, method=method)
    x0 = jax.lax.stop_gradient(jnp.concatenate([s.dmu.ravel(), s.lnu]))
    psi0 = jax.lax.stop_gradient(s.psi)
    x = _fixed_point((model, U, law, eta), x0, psi0)
    psi, rho, lnu, J, i, rho_CG = _final(model, U, law, eta, x, psi0)
    S, N = model.el.n_species, model.grid.N
    return SteadyState(psi=psi, dmu=x[:S * N].reshape(S, N), lnu=lnu, rho=rho, J=J, i=i,
                       rho_CG=rho_CG, converged=s.converged, err=s.err, iters=s.iters)
