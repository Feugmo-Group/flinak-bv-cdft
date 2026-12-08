"""Electrode kinetics of the inner/outer model (plan P2.4c).

Reactions ox + n e- <-> red at the electrode, with red either the metal (for
Cr -> Cr2+, Ni -> Ni2+) or a dissolved trace ion (Cr2+ -> Cr3+). The rate,
anodic (oxidation) positive, in mol cm^-2 s^-1, is the thermodynamically
consistent generalized Butler-Volmer form (Bazant, Acc. Chem. Res. 46, 1144
(2013)) evaluated at the reaction plane:

    r = (k0 / gamma_TS) [ a_red e^{(1-alpha) n f eta'} - a_ox e^{-alpha n f eta'} ],
    eta' = E - phi_rp - E0,       f = e / kT,
    a_i  = (c_i,outer / c0) exp(-Z_i f phi_rp)       (dissolved species; metal: a = theta),
    gamma_TS = exp(alpha dmu_ox,rp + (1 - alpha) dmu_red,rp).

phi_rp and dmu_rp come from the inner (double-layer) table at the local drop
U = E - E_pzc. phi_rp is the zone-averaged potential vs the bulk at the
reaction plane, taken as the oxidized ion's zone; both activities of a reaction
are evaluated at that one plane. dmu_rp,i is species i's excess chemical
potential at its zone. a_i is the local activity, which is uniform across an
equilibrium double layer. The Nernst potential depends on
bulk quantities only, since gamma_TS cancels at equilibrium and
c_outer e^{-Z f phi_rp} is the activity that is constant across an equilibrium
double layer. Away from equilibrium the double layer acts through phi_rp (PNP
and DDFT) and dmu_rp (DDFT only). With no EDL (phi_rp = dmu_rp = 0) this is
plain Butler-Volmer.

c0 = 1 mol/L = 1e-3 mol/cm^3 sets the scale of E0 (formal potentials).
"""

from typing import Sequence

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from ionax.bvddft.inner import FrumkinTable

FARADAY = 96485.33212
C0 = 1e-3   # mol/cm^3 (1 mol/L)


class InnerEDL(eqx.Module):
    """phi_rp(U), dmu_rp(U), ln F(U) for the trace species, linearly interpolated in U."""

    U: jnp.ndarray        # (P,)
    phi_rp: jnp.ndarray   # (P, St) V
    dmu_rp: jnp.ndarray   # (P, St) kT
    ln_F: jnp.ndarray     # (P, St) ln(zone concentration / outer concentration)
    E_pzc: jnp.ndarray    # V vs reference (fit parameter)

    @classmethod
    def from_table(cls, table: FrumkinTable, species: Sequence[str], E_pzc):
        idx = [list(table.names).index(s) for s in species]
        f = lambda a: jnp.asarray(np.asarray(a)[:, idx], dtype=jnp.float64)
        return cls(U=jnp.asarray(table.U), phi_rp=f(table.phi_rp), dmu_rp=f(table.dmu_rp),
                   ln_F=f(table.ln_F), E_pzc=jnp.asarray(E_pzc, dtype=jnp.float64))

    @classmethod
    def none(cls, n_species):
        """No double layer: phi_rp = dmu_rp = ln F = 0 (plain Butler-Volmer)."""
        z = jnp.zeros((2, n_species))
        return cls(U=jnp.array([-10.0, 10.0]), phi_rp=z, dmu_rp=z, ln_F=z, E_pzc=jnp.asarray(0.0))

    def at(self, E):
        U = E - self.E_pzc
        interp = jax.vmap(lambda col: jnp.interp(U, self.U, col), in_axes=1)
        return interp(self.phi_rp), interp(self.dmu_rp)

    def ln_F_at(self, E):
        U = E - self.E_pzc
        return jax.vmap(lambda col: jnp.interp(U, self.U, col), in_axes=1)(self.ln_F)


class Reaction(eqx.Module):
    ox: int = eqx.field(static=True)       # trace-species index of the oxidized ion
    red: int = eqx.field(static=True)      # trace-species index of the reduced ion, or -1 = metal
    n: float = eqx.field(static=True)
    E0: jnp.ndarray                        # formal potential [V vs reference]
    log10_k0: jnp.ndarray                  # k0 in mol cm^-2 s^-1
    alpha: jnp.ndarray                     # cathodic transfer coefficient
    log10_rL: jnp.ndarray = None           # optional anodic limiting rate [mol cm^-2 s^-1]
                                           # (e.g. product-salt saturation / film transport)
    log10_csat: jnp.ndarray = None         # optional solubility of the ox ion [mol/cm^3]: the
                                           # anodic term is switched off as its outer surface
                                           # concentration reaches c_sat (saturation limit)


def _sat_factor(rx, c_surf, width=1e-3):
    """Smooth (1 - c_ox/c_sat)_+ on the anodic term; 1 when no solubility is set.

    Dissolution then pins the surface concentration near c_sat and the current
    becomes the transport-limited flux of the outer diffusion (~ t^-1/2 in a
    stagnant melt), the precipitation limit of a sparingly soluble product.
    """
    if rx.log10_csat is None:
        return 1.0
    s = 1.0 - c_surf[rx.ox] / 10.0 ** rx.log10_csat
    # softplus: the tail above saturation decays exponentially, so even a very fast
    # kinetic rate overshoots c_sat only by ~ width * ln(r_kinetic / r_transport)
    return width * jax.nn.softplus(s / width)


class Electrode(eqx.Module):
    """form="frumkin": the generalized BV above (activities at the reaction plane,
    transition-state excess). form="concentration": the Liu (2020) / Chen (2022)
    BV-DDFT form, r = k0 [a_red e^{(1-alpha) n f (E-E0)} - (F_ox c_ox / c0) e^{-alpha n f (E-E0)}]
    with the zone concentration F_ox(U) c_ox from the inner table. The metal-side
    potential E is used unsplit, so the double layer enters only through the
    reaction-zone concentration (well conditioned at strong coupling, where
    phi_rp and dmu_rp are each tens of kT and nearly cancel; plan P2.4e). E0 is
    then a fitted effective potential, and the equilibrium condition carries
    ln F(U_eq) (as with Liu's rho0 = equilibrium zone density, Eq. 11)."""

    reactions: tuple
    Z: jnp.ndarray          # (St,) trace-species valences
    VT: float = eqx.field(static=True)
    form: str = eqx.field(static=True, default="frumkin")
    ts_excess: bool = eqx.field(static=True, default=True)   # gamma_TS from dmu_rp (False: gamma_TS = 1)

    def rates(self, E, c_surf, edl: InnerEDL, theta=1.0):
        """Reaction rates r_j (J,) at electrode potential E, outer surface conc c_surf (St,)."""
        if self.form == "concentration":
            return self._rates_concentration(E, c_surf, edl, theta)
        phi, dmu = edl.at(E)
        f = 1.0 / self.VT
        out = []
        for rx in self.reactions:
            a_ox = (c_surf[rx.ox] / C0) * jnp.exp(-self.Z[rx.ox] * f * phi[rx.ox])
            if rx.red < 0:
                # metal + m F- -> MF_m^(Z_ox) + n e-, m = n - Z_ox (0 for a bare ion): the m ligands
                # come from the reaction plane, where the F- activity is a_F,b e^{+f phi} at
                # equilibrium; with it the Nernst potential stays the bulk one for any Z_ox
                a_red = theta * jnp.exp((rx.n - self.Z[rx.ox]) * f * phi[rx.ox])
                dmu_red = 0.0
            else:
                # both activities at the same (this reaction's) plane: the phi terms then
                # cancel exactly at equilibrium since Z_ox - Z_red = n
                a_red = (c_surf[rx.red] / C0) * jnp.exp(-self.Z[rx.red] * f * phi[rx.ox])
                dmu_red = dmu[rx.red]
            g_ts = (jnp.exp(rx.alpha * dmu[rx.ox] + (1.0 - rx.alpha) * dmu_red) if self.ts_excess
                    else 1.0)
            eta = E - phi[rx.ox] - rx.E0
            x = rx.n * f * eta
            out.append(10.0 ** rx.log10_k0 / g_ts
                       * (_sat_factor(rx, c_surf) * a_red * jnp.exp((1.0 - rx.alpha) * x)
                          - a_ox * jnp.exp(-rx.alpha * x)))
        return self._limit(jnp.stack(out))

    def _rates_concentration(self, E, c_surf, edl, theta):
        lnF = edl.ln_F_at(E)
        f = 1.0 / self.VT
        out = []
        for rx in self.reactions:
            a_ox = (c_surf[rx.ox] / C0) * jnp.exp(lnF[rx.ox])
            a_red = theta if rx.red < 0 else (c_surf[rx.red] / C0) * jnp.exp(lnF[rx.red])
            x = rx.n * f * (E - rx.E0)
            out.append(10.0 ** rx.log10_k0
                       * (_sat_factor(rx, c_surf) * a_red * jnp.exp((1.0 - rx.alpha) * x)
                          - a_ox * jnp.exp(-rx.alpha * x)))
        return self._limit(jnp.stack(out))

    def _limit(self, r):
        """Series anodic limit r / (1 + r+/r_L) for reactions that define log10_rL."""
        out = []
        for rx, rj in zip(self.reactions, r):
            if rx.log10_rL is not None:
                rj = rj / (1.0 + jax.nn.relu(rj) / 10.0 ** rx.log10_rL)
            out.append(rj)
        return jnp.stack(out)

    def fluxes(self, r):
        """Production fluxes N_i (St,) into the melt from the rates r (J,)."""
        N = jnp.zeros_like(self.Z)
        for rx, rj in zip(self.reactions, r):
            N = N.at[rx.ox].add(rj)
            if rx.red >= 0:
                N = N.at[rx.red].add(-rj)
        return N

    def current(self, r):
        """Anodic current density [A/cm^2]."""
        return FARADAY * sum(rx.n * rj for rx, rj in zip(self.reactions, r))

    def solve_E(self, E_app, c_surf, edl, R_s=0.0, theta=1.0, iters=30):
        """Electrode potential with a series resistance: E = E_app - i(E) R_s [ohm cm^2]."""
        if R_s == 0.0:
            return E_app
        def body(_, E):
            g = lambda e: e - E_app + self.current(self.rates(e, c_surf, edl, theta)) * R_s
            val, d = jax.jvp(g, (E,), (jnp.ones_like(E),))
            return E - val / d
        return jax.lax.fori_loop(0, iters, body, E_app)


def frumkin_factor(edl: InnerEDL, E, j, Z_ox, n, alpha, VT, ts_excess=True):
    """Double-layer factor D of a metal-dissolution reaction in the form="frumkin" rate law:
    r = D(U) r_BV(bulk), with D = exp[(alpha n - Z_ox) f phi_rp - alpha dmu_rp] (1 for no EDL).

    Both the forward and the back term carry D, so the equilibrium potential is the bulk Nernst
    potential for every closure. For a bare ion (Z_ox = n), D = exp[-(1 - alpha) n f phi_rp - alpha dmu]."""
    phi, dmu = edl.at(E)
    lnD = (alpha * n - Z_ox) * phi[j] / VT - (alpha * dmu[j] if ts_excess else 0.0)
    return jnp.exp(lnD)
