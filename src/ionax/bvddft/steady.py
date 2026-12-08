"""Stable (steady) state of the reaction-diffusion cDFT (Liu 2020, Eq. 10).

One reacting cation species (index ``reacting``) carries the reaction-
diffusion chemical potential beta*mu_rd = ln u; all other species are in
equilibrium with the reservoir. The loop, per iteration:

  1. Newton-Poisson-Boltzmann for psi with dmu_ex and ln u frozen;
  2. equilibrium response A = rho_b exp(-Z psi - dmu) of the reacting species,
     Slotboom sub-solve for ln u (damped by 1/2);
  3. densities, then FMT + MSA excess mu, damped by an adaptive alpha.

It stops when max(|d dmu|, |d ln u|) < tol, then does one consistent pass.
The damping schedule and all guards follow
examples/yuliu2020/tutorial_yuliu2020.py, so results can be compared to
round-off. The whole solve is one jitted lax.while_loop.
"""

from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from ionax.bvddft import units
from ionax.bvddft.functional1d import RHO_CAP, ExcessFunctional
from ionax.bvddft.grid1d import Grid1D
from ionax.bvddft.params import Electrolyte
from ionax.bvddft.poisson1d import EXP_LO, newton_pb, wall_masks
from ionax.bvddft.slotboom1d import ReactionZone, slotboom

_HIST = 50  # length of the error history used by the damping schedule
_HYBRID_WARMUP = 200  # damped-Picard iterations before Anderson in method="hybrid"
_AA_STEP_CAP = 2.0    # max-norm cap on one Anderson step [kT]


class SteadyState(NamedTuple):
    psi: jnp.ndarray        # (N,) e phi / kT
    dmu: jnp.ndarray        # (S, N) beta (mu_ex - mu_ex_bulk)
    lnu: jnp.ndarray        # (N,) beta mu_rd of the reacting species
    rho: jnp.ndarray        # (S, N) nm^-3
    J: jnp.ndarray          # areal reaction flux [nm^-2 s^-1], anodic positive
    i: jnp.ndarray          # current density [A/cm^2], anodic positive
    rho_CG: jnp.ndarray     # reaction-zone density [nm^-3]
    converged: jnp.ndarray
    err: jnp.ndarray
    iters: jnp.ndarray


class SteadyModel(eqx.Module):
    el: Electrolyte
    grid: Grid1D
    functional: ExcessFunctional
    walls: jnp.ndarray      # (S, N)
    zone: ReactionZone
    reacting: int = eqx.field(static=True)
    n_elec: float = eqx.field(static=True)
    rho_cap: float = eqx.field(static=True, default=RHO_CAP)

    @classmethod
    def build(cls, el: Electrolyte, grid: Grid1D, reacting=0, n_elec=1, Delta=None,
              use_msa=True, msa="local", fmt="rosenfeld", dmu_clip=(-30.0, 60.0),
              rho_cap=RHO_CAP):
        """dmu_clip and rho_cap are numerical guards; the defaults reproduce the
        dilute Liu (2020) tutorial. For molten salts use wide values, e.g.
        dmu_clip=(-500, 500), rho_cap=1e4 (plan P2.3: the tutorial guards cut
        off real contact physics there)."""
        sigma = np.asarray(el.sigma)
        return cls(el=el, grid=grid,
                   functional=ExcessFunctional(el, grid, use_msa, msa, fmt, dmu_clip, rho_cap),
                   walls=wall_masks(sigma, grid),
                   zone=ReactionZone(float(sigma[reacting]), grid, Delta),
                   reacting=int(reacting), n_elec=float(n_elec), rho_cap=float(rho_cap))

    @property
    def ln_cap(self):
        return float(np.log(self.rho_cap))

    def cold_start(self, U):
        psi0 = U / self.el.VT
        S, N = self.el.n_species, self.grid.N
        return (jnp.zeros((S, N)), jnp.zeros(N), psi0 * jnp.exp(-self.grid.z / 3.0))

    # --- pieces of one iteration -------------------------------------------------
    def _lnb(self, dmu, lnu):
        lnb = jnp.log(self.el.rho_b)[:, None] - dmu
        return lnb.at[self.reacting].add(lnu)

    def _response(self, psi, dmu):
        """Equilibrium response A of the reacting species."""
        r = self.reacting
        lnA = jnp.log(self.el.rho_b[r]) - self.el.Z[r] * psi - dmu[r]
        return jnp.where(self.walls[r], 0.0, jnp.exp(jnp.clip(lnA, EXP_LO, self.ln_cap)))

    def _densities(self, psi, dmu, lnu, A):
        arg = jnp.log(self.el.rho_b)[:, None] - self.el.Z[:, None] * psi[None, :] - dmu
        rho = jnp.where(self.walls, 0.0, jnp.exp(jnp.clip(arg, EXP_LO, self.ln_cap)))
        rho_r = jnp.where(self.walls[self.reacting], 0.0,
                          jnp.minimum(A * jnp.exp(lnu), self.rho_cap))
        return rho.at[self.reacting].set(rho_r)

    def _psi(self, psi, dmu, lnu, psi0):
        return newton_pb(psi, self._lnb(dmu, lnu), self.el.Z, self.walls, self.el.lB,
                         psi0, self.grid, ln_cap=self.ln_cap)

    def _slotboom(self, A, law, eta):
        k_a, k_c = law.rates(eta, self.el.VT)
        return slotboom(A, self.el.D[self.reacting], k_a, k_c, law.rho0, self.zone,
                        self.grid)


def solve_steady(model: SteadyModel, U, law, eta=0.0, warm=None, tol=5e-4,
                 max_iter=3000, alpha=None, method="picard", anderson_m=6,
                 anderson_beta=0.05):
    """Steady state at electrode potential U [V] (phi(0) = U, phi(L) = 0).

    law: a rate law from ``kinetics``; eta: overpotential passed to it [V].
    warm: (dmu, lnu, psi) from a previous state, or None for a cold start.
    method: "picard" (the tutorial's damped iteration; alpha is its initial
      excess-mu damping) or "anderson" (Anderson acceleration of the same
      fixed-point map with depth anderson_m and mixing anderson_beta; for
      strongly coupled systems such as molten salts with the nonlocal MSA).
      The undamped map is strongly expansive there, so beta must be small:
      0.02-0.05 converges, 0.2 diverges (FLiNaK, eps = 2).
      "hybrid": 200 damped-Picard iterations, then Anderson (robust from cold
      starts; the recommended choice for molten salts).

    Scalars are converted to arrays here so that new values of U, eta, tol or
    alpha reuse the compiled solver instead of triggering a recompile.
    """
    f = lambda x: None if x is None else jnp.asarray(x, dtype=jnp.float64)
    return _solve_steady(model, f(U), law, f(eta), warm, f(tol),
                         jnp.asarray(max_iter, dtype=jnp.int32), f(alpha), method,
                         anderson_m, f(anderson_beta))


@eqx.filter_jit
def _solve_steady(model, U, law, eta, warm, tol, max_iter, alpha, method="picard",
                  anderson_m=6, anderson_beta=None):
    el = model.el
    psi0 = U / el.VT
    dmu, lnu, psi = model.cold_start(U) if warm is None else warm
    if method == "picard":
        if alpha is None:
            a0 = jnp.abs(psi0) * jnp.max(jnp.abs(el.Z))
            alpha = jnp.where(a0 < 10, 0.10, jnp.where(a0 < 25, 0.05, 0.025))
        it, dmu, lnu, psi, converged, err = _picard(model, law, eta, psi0, dmu, lnu, psi,
                                                    tol, max_iter, alpha)
    elif method in ("anderson", "hybrid"):
        beta = jnp.asarray(0.05 if anderson_beta is None else anderson_beta)
        it0 = jnp.asarray(0, jnp.int32)
        if method == "hybrid":
            # a short damped-Picard warm-up brings cold starts into Anderson's basin
            a0 = jnp.abs(psi0) * jnp.max(jnp.abs(el.Z))
            alpha = jnp.where(a0 < 10, 0.10, jnp.where(a0 < 25, 0.05, 0.025)) if alpha is None else alpha
            it0, dmu, lnu, psi, _, _ = _picard(model, law, eta, psi0, dmu, lnu, psi, tol,
                                               jnp.minimum(max_iter, _HYBRID_WARMUP), alpha)
        it, dmu, lnu, psi, converged, err = _anderson(model, law, eta, psi0, dmu, lnu, psi,
                                                      tol, max_iter - it0, anderson_m, beta)
        it = it + it0
    else:
        raise ValueError(f"unknown method {method!r}")

    # final consistent pass
    psi = model._psi(psi, dmu, lnu, psi0)
    A = model._response(psi, dmu)
    lnu, J, rho_CG = model._slotboom(A, law, eta)
    rho = model._densities(psi, dmu, lnu, A)
    return SteadyState(psi=psi, dmu=dmu, lnu=lnu, rho=rho, J=J,
                       i=units.flux_to_A_cm2(J, model.n_elec), rho_CG=rho_CG,
                       converged=converged, err=err, iters=it)


def _picard(model, law, eta, psi0, dmu, lnu, psi, tol, max_iter, alpha):
    """The tutorial's damped iteration (ln u damped by 1/2, dmu by adaptive alpha)."""
    el = model.el

    def cond(c):
        it, *_, done = c
        return (it < max_iter) & (~done)

    def body(c):
        it, dmu, lnu, psi, alpha, hist, _, _ = c
        psi = model._psi(psi, dmu, lnu, psi0)
        A = model._response(psi, dmu)
        lnu_new, _, _ = model._slotboom(A, law, eta)
        derr_u = jnp.max(jnp.abs(lnu_new - lnu))
        lnu = lnu + 0.5 * (lnu_new - lnu)

        rho = model._densities(psi, dmu, lnu, A)
        dmu_new = model.functional(rho, el, model.grid)
        derr = jnp.max(jnp.abs(dmu_new - dmu))
        dmu = dmu + alpha * (dmu_new - dmu)

        err = jnp.maximum(derr, derr_u)
        hist = hist.at[it % _HIST].set(err)
        n = it + 1                                   # length of the error history
        e1, e2, e3 = hist[it % _HIST], hist[(it - 1) % _HIST], hist[(it - 2) % _HIST]
        rising = (n > 4) & (e1 > e2) & (e2 > e3)
        falling = (n % _HIST == 0) & (e1 < 0.3 * hist[(it + 1) % _HIST])
        alpha = jnp.where(rising, jnp.maximum(alpha * 0.7, 0.004),
                          jnp.where(falling, jnp.minimum(alpha * 1.25, 0.2), alpha))
        finite = jnp.isfinite(err)
        converged = finite & (err < tol)
        return n, dmu, lnu, psi, alpha, hist, converged, (~finite) | converged

    init = (jnp.asarray(0, jnp.int32), dmu, lnu, psi, jnp.asarray(alpha, float),
            jnp.full(_HIST, jnp.inf), False, False)
    it, dmu, lnu, psi, _, hist, converged, _ = jax.lax.while_loop(cond, body, init)
    return it, dmu, lnu, psi, converged, hist[(it - 1) % _HIST]


def _anderson(model, law, eta, psi0, dmu, lnu, psi, tol, max_iter, m, beta):
    """Anderson acceleration (type II) of x -> G(x), x = (dmu, ln u) [kT].

    G is one undamped pass: Newton-PB, Slotboom, excess functional. The residual
    f = G(x) - x uses the same max-norm as the Picard error. If the residual
    exceeds 10x the best one so far, the history is dropped and a plain mixing
    step x + beta f is taken from the best iterate (restart safeguard).
    """
    el = model.el
    S, N = dmu.shape
    n = S * N + N

    def split(x):
        return x[:S * N].reshape(S, N), x[S * N:]

    def G(x, psi):
        d, u = split(x)
        psi = model._psi(psi, d, u, psi0)
        A = model._response(psi, d)
        u_new, _, _ = model._slotboom(A, law, eta)
        rho = model._densities(psi, d, u, A)
        d_new = model.functional(rho, el, model.grid)
        return jnp.concatenate([d_new.ravel(), u_new]), psi

    def cond(c):
        return (c["it"] < max_iter) & (~c["done"])

    def body(c):
        x, psi = c["x"], c["psi"]
        g, psi = G(x, psi)
        f = g - x
        err = jnp.max(jnp.abs(f))
        finite = jnp.isfinite(err)

        # update the difference history with the previous iterate
        k = c["it"]
        slot = (k - 1) % m
        has_prev = k > 0
        dX = jnp.where(has_prev, c["DX"].at[slot].set(x - c["x_prev"]), c["DX"])
        dF = jnp.where(has_prev, c["DF"].at[slot].set(f - c["f_prev"]), c["DF"])
        count = jnp.where(has_prev, jnp.minimum(c["count"] + 1, m), c["count"])

        # least squares  min_gamma || f - dF^T gamma ||  over the valid rows
        valid = jnp.arange(m) < count
        dFv = jnp.where(valid[:, None], dF, 0.0)
        dXv = jnp.where(valid[:, None], dX, 0.0)
        M = dFv @ dFv.T
        reg = 1e-12 * (jnp.trace(M) + 1e-300)
        M = M + jnp.diag(jnp.where(valid, reg, 1.0))
        gamma = jnp.linalg.solve(M, dFv @ f)
        step = beta * f - (dXv + beta * dFv).T @ gamma
        smax = jnp.max(jnp.abs(step))
        step = step * jnp.minimum(1.0, _AA_STEP_CAP / jnp.maximum(smax, 1e-300))
        x_aa = x + step

        # restart safeguard: on blow-up, drop the history and take a plain
        # mixing step from the best iterate along *its own* residual
        better = finite & (err < c["best_err"])
        best_err = jnp.where(better, err, c["best_err"])
        best_x = jnp.where(better, x, c["best_x"])
        best_f = jnp.where(better, f, c["best_f"])
        bad = (~finite) | (err > 10.0 * best_err)
        x_new = jnp.where(bad, best_x + beta * best_f, x_aa)
        count = jnp.where(bad, 0, count)

        converged = finite & (err < tol)
        return dict(it=k + 1, x=jnp.where(converged, x, x_new), psi=psi, x_prev=x, f_prev=f,
                    DX=dX, DF=dF, count=count, best_err=best_err, best_x=best_x, best_f=best_f,
                    err=err, converged=converged, done=converged)

    x0 = jnp.concatenate([dmu.ravel(), lnu])
    init = dict(it=jnp.asarray(0, jnp.int32), x=x0, psi=psi, x_prev=x0, f_prev=jnp.zeros(n),
                DX=jnp.zeros((m, n)), DF=jnp.zeros((m, n)), count=jnp.asarray(0, jnp.int32),
                best_err=jnp.asarray(jnp.inf), best_x=x0, best_f=jnp.zeros(n),
                err=jnp.asarray(jnp.inf),
                converged=jnp.asarray(False), done=jnp.asarray(False))
    c = jax.lax.while_loop(cond, body, init)
    d, u = split(c["x"])
    return c["it"], d, u, c["psi"], c["converged"], c["err"]


def warm_of(state: SteadyState):
    return state.dmu, state.lnu, state.psi
