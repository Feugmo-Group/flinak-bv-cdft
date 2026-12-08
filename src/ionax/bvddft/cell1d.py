"""Full 1D electrochemical cell of the inner/outer BV-DDFT model (plan P2.4d).

    electrode potential program E_app(t)   (hold or linear sweep)
      -> series resistance: E = E_app - i R_s
      -> reaction rates at the reaction plane (electrode.Electrode, InnerEDL)
      -> production fluxes of the trace ions -> outer diffusion (outer1d)
    + a lumped cathodic background current i_c(E) (impurity/oxidant reduction in
      unpurified melts; Chan 2023 fits one in its Evans diagrams):
         i_c = - i_c0 exp(-(E - E_c) / b_c) / (1 + i_c0 exp(-(E - E_c) / b_c) / i_lim),
      a Tafel branch that saturates at the mass-transport limit i_lim.

Everything is an equinox Module with array leaves, so the simulated i(t) is
differentiable in every kinetic, EDL and background parameter (for fits).
"""

from typing import NamedTuple

import equinox as eqx
import jax
import jax.numpy as jnp

from ionax.bvddft.electrode import Electrode, InnerEDL
from ionax.bvddft.outer1d import OuterModel, integrate_outer


class Hold(eqx.Module):
    E: jnp.ndarray

    def __call__(self, t):
        return self.E


class Sweep(eqx.Module):
    E_start: jnp.ndarray
    rate: jnp.ndarray      # V/s

    def __call__(self, t):
        return self.E_start + self.rate * t


class Background(eqx.Module):
    """Lumped cathodic current [A/cm^2] (negative), Tafel + limiting current."""

    log10_ic0: jnp.ndarray   # A/cm^2 at E = E_c
    E_c: jnp.ndarray         # V
    b_c: jnp.ndarray         # V (natural-log slope)
    log10_ilim: jnp.ndarray  # A/cm^2

    def __call__(self, E):
        tafel = 10.0 ** self.log10_ic0 * jnp.exp(-(E - self.E_c) / self.b_c)
        return -tafel / (1.0 + tafel / 10.0 ** self.log10_ilim)

    @classmethod
    def off(cls):
        return cls(log10_ic0=jnp.asarray(-30.0), E_c=jnp.asarray(0.0), b_c=jnp.asarray(1.0),
                   log10_ilim=jnp.asarray(0.0))


class Film(eqx.Module):
    """K3CrF6-type salt film formed by the ion ``ion`` (plan P2.5; Chan et al. 2023).

    State Gamma [mol of ion per cm^2] stored in the film. At the electrode:
      precipitation  N_p = k_p (c_s - c_sat)   when c_s > c_sat,
      redissolution  N_p = -k_p (c_sat - c_s)  while Gamma > 0 (smoothly switched off at 0),
    where c_s is the ion's outer surface concentration; N_p leaves the melt.
    Thickness delta = Gamma * V_m / (1 - porosity), V_m = molar volume per mol of ion.
    Transport through the saturated film limits the anodic rate of reactions that
    produce the ion: 1/r = 1/r_BV + delta / (D_f c_sat), which gives the limiting
    current i_L = n F D_f c_sat / delta of Chan 2023.
    """

    ion: int = eqx.field(static=True)   # trace-species index (Cr3+)
    c_sat: jnp.ndarray                  # mol/cm^3 (5.06e-5 = 5.06e-2 M, Chan 2023)
    log10_kp: jnp.ndarray               # cm/s
    log10_Df: jnp.ndarray               # cm^2/s, effective diffusivity through the film
    Vm: jnp.ndarray                     # cm^3 per mol of ion (K3CrF6: 283.28/2.66 = 106.5)
    porosity: jnp.ndarray
    Gamma_min: float = eqx.field(static=True, default=1e-10)
    # further ions whose producing reactions the film also limits (a mixed K-Cr-Ni-F film,
    # Chan 2024); by default only the film's own ion
    limit_ions: tuple = eqx.field(static=True, default=())

    def limits(self, ion):
        return ion == self.ion or ion in self.limit_ions

    def thickness(self, Gamma):
        return Gamma * self.Vm / (1.0 - self.porosity)

    def precipitation(self, c_s, Gamma):
        """Smooth switches (width 1e-3 c_sat): a hard on/off at saturation makes the
        step-size controller chatter (max_steps reached)."""
        w = 1e-3 * self.c_sat
        dc = c_s - self.c_sat
        grow = w * jax.nn.softplus(dc / w)
        dissolve = w * jax.nn.softplus(-dc / w) * Gamma / (Gamma + self.Gamma_min)
        return 10.0 ** self.log10_kp * (grow - dissolve)

    def limit(self, r, Gamma):
        """Series film-transport limit on the anodic part of a rate r [mol cm^-2 s^-1]."""
        resist = self.thickness(Gamma) / (10.0 ** self.log10_Df * self.c_sat)
        return r / (1.0 + jax.nn.relu(r) * resist)


class Front(eqx.Module):
    """Moving dealloying front of a binary alloy (plan P2.4; Chan 2024/2025).

    Selective dissolution of the less noble metal (Cr) at the front leaves a porous
    layer of depth h filled with (saturated) melt. State h [cm]:
        dh/dt = r_M / c_dep,
    where r_M is the anodic dissolution rate of the metal into ion ``ion`` and
    c_dep [mol/cm^3] the amount removed per unit volume (Chan 2024: 0.034).
    The product must leave through the pores: a series transport resistance
    h / (D_p c_sat) on that anodic rate (D_p: effective pore diffusivity, porosity
    and tortuosity included), so late-time Q grows like sqrt(t) (pore-diffusion
    control), as observed at +2.10 V.
    """

    ion: int = eqx.field(static=True)
    c_dep: jnp.ndarray       # mol/cm^3
    log10_Dp: jnp.ndarray    # cm^2/s
    c_sat: jnp.ndarray       # mol/cm^3 (pores saturated with the product salt)
    mode: str = eqx.field(static=True, default="kinetic")
    E_crit: jnp.ndarray = None   # V, critical dealloying potential (mode "percolation")
    E_width: float = eqx.field(static=True, default=0.01)
    h_min: jnp.ndarray = 1e-6    # cm; regularizes h -> 0 and, as a fitted parameter, is the
                                 # percolation incubation length (constant rate until h ~ h_min)
    # internal surface of the dealloyed layer: reactions dissolving a metal into one of
    # area_ions run on an area 1 + area_Sv * h per geometric area (area_Sv in 1/cm, e.g.
    # 4 phi_s / lambda for ligaments of width lambda and solid fraction phi_s)
    area_Sv: jnp.ndarray = 0.0
    area_ions: tuple = eqx.field(static=True, default=())

    def area_factor(self, h):
        return 1.0 + self.area_Sv * h

    def resistance(self, h):
        return h / (10.0 ** self.log10_Dp * self.c_sat)

    def percolation_rate(self, E, h, film_len=0.0):
        """mode 'percolation' (Stage II, Chan 2024): above the critical dealloying potential
        a percolating front advances, limited by transport through the melt-filled pores:
        dh/dt = s(E) D_p c_sat / (c_dep (sqrt(h^2 + h_min^2) + L_f)), s a smooth step at E_crit.
        Gives h ~ sqrt(t). The Cr released, c_dep dh/dt, enters the melt as the front's ion.
        L_f = delta_f D_p / D_f is a salt film on the surface expressed as an equivalent
        pore length: the product crosses pores and film in series, so a growing film slows
        the front (without it the front keeps feeding a saturated surface and the coupled
        system runs away)."""
        s_on = jax.nn.sigmoid((E - self.E_crit) / self.E_width)
        # smooth regularization sqrt(h^2 + h_min^2): a max() kink at h_min (where every run
        # starts) made the step controller reject ~57 % of steps and sometimes diverge
        return s_on * 10.0 ** self.log10_Dp * self.c_sat / (
            self.c_dep * (jnp.sqrt(h**2 + self.h_min**2) + film_len))


class AlloyDiffusion(eqx.Module):
    """Solid-state supply of the dissolving metal from inside the alloy (plan P2.4/P2.6).

    c(y, t) [mol/cm^3] of the dissolving metal (Cr) at depth y below the surface,
    dc/dt = D_s d2c/dy2, with the dissolution rate r_M as the outgoing flux at
    y = 0 and c = c0 deep inside. The metal activity at the surface,
    theta = c(0) / c0, multiplies the anodic term of that metal's reactions. With
    fast kinetics this gives the solid-side Cottrell current
    i = n F c0 sqrt(D_s / (pi t)); Chan 2024's +1.75 V current at 1 s
    (3.4e-4 A/cm2) matches it with the lattice D_Cr = 8.7e-15 cm2/s.
    D_s is effective and can include grain-boundary and dislocation fast paths.
    The surface value is algebraic (quasi-steady supply = dissolution, solved in
    Cell1D._theta_surface), so fast kinetics do not make the ODE stiff.
    """

    grid: object             # OuterGrid in the alloy (y from the surface)
    c0: jnp.ndarray          # mol/cm^3 bulk content (Ni20Cr: ~0.029 mol Cr/cm^3)
    log10_Ds: jnp.ndarray    # cm^2/s
    ion: int = eqx.field(static=True)   # trace ion produced by this metal (Cr3+)


class CellResult(NamedTuple):
    t: jnp.ndarray
    E_app: jnp.ndarray
    E: jnp.ndarray
    i: jnp.ndarray          # total current [A/cm^2]
    i_rx: jnp.ndarray       # (T, J) partial currents of the reactions
    c_surf: jnp.ndarray     # (T, St)
    c: jnp.ndarray          # (T, St, N) outer profiles [mol/cm^3]
    stats: dict
    Gamma: jnp.ndarray = None   # (T,) film inventory [mol/cm^2] when a Film is attached
    h: jnp.ndarray = None       # (T,) dealloying-front depth [cm] when a Front is attached
    theta: jnp.ndarray = None   # (T,) surface activity of the dissolving metal (AlloyDiffusion)


class Cell1D(eqx.Module):
    outer: OuterModel
    electrode: Electrode
    edl: InnerEDL
    background: Background
    R_s: jnp.ndarray         # ohm cm^2
    film: Film = None
    front: Front = None
    alloy: AlloyDiffusion = None
    Rs_t: jnp.ndarray = None  # optional R_s(t) table: times [s] ...
    Rs_v: jnp.ndarray = None  # ... and values [ohm cm^2]; linear interpolation, constant outside the table
    E_newton_iters: int = eqx.field(static=True, default=10)   # iR solve: Newton steps
    E_bisect_steps: int = eqx.field(static=True, default=0)    # bracketing steps before Newton
    E_bracket: float = eqx.field(static=True, default=1.0)     # V, half-width of the bracket

    def _rates(self, E, c_surf, Gamma, h=0.0, theta=1.0):
        if self.alloy is None:
            r = self.electrode.rates(E, c_surf, self.edl)
        else:
            # metal activity theta for reactions dissolving the alloy's metal into alloy.ion
            r = self.electrode.rates(E, c_surf, self.edl, theta=1.0)
            r_theta = self.electrode.rates(E, c_surf, self.edl, theta=theta)
            r = jnp.stack([r_theta[j] if (rx.red < 0 and rx.ox == self.alloy.ion) else r[j]
                           for j, rx in enumerate(self.electrode.reactions)])
        if self.film is None and self.front is None:
            return r
        out = []
        for rx, rj in zip(self.electrode.reactions, r):
            resist = 0.0
            if self.film is not None and self.film.limits(rx.ox):
                resist = resist + self.film.thickness(Gamma) / (10.0 ** self.film.log10_Df * self.film.c_sat)
            if self.front is not None and self.front.mode == "kinetic" and rx.ox == self.front.ion and rx.red < 0:
                resist = resist + self.front.resistance(h)
            if self.front is not None and rx.red < 0 and rx.ox in self.front.area_ions:
                rj = rj * self.front.area_factor(h)
            out.append(rj / (1.0 + jax.nn.relu(rj) * resist))
        return jnp.stack(out)

    def _alloy_rate(self, r):
        """Net dissolution rate of the alloy's metal [mol cm^-2 s^-1]."""
        tot = 0.0
        for rx, rj in zip(self.electrode.reactions, r):
            if rx.red < 0 and rx.ox == self.alloy.ion:
                tot = tot + rj
        return tot

    def _theta_surface(self, t, c_surf, prog, Gamma, h, c1):
        """Surface activity from the quasi-steady balance supply = dissolution:
        D_s (c1 - c0 theta) / h0 = r_M(theta). r_M rises monotonically with theta, so
        20 bisection steps in log(theta) bracket the root; one Newton step on top gives exact first
        derivatives by the implicit function theorem. Removing the surface node from
        the time integration removes the stiffness of fast kinetics at high potential
        (P2.6: at +1.75 V the pure-Cr rate constant exceeds the supply by ~1e12)."""
        al = self.alloy
        Ds, h0 = 10.0 ** al.log10_Ds, al.grid.h[0]
        tmax = jnp.clip(c1 / al.c0, 0.0, 1.0)

        def g(th):
            _, r = self._state(t, c_surf, prog, Gamma, h, th)
            return Ds * (c1 - al.c0 * th) / h0 - self._alloy_rate(r)

        # bisection in log10(theta) over [-40, log10 tmax]: theta spans ~16 decades in
        # practice and relative precision is what matters (20 steps: 0.2 % in theta)
        def bis(_, lohi):
            lo, hi = lohi
            mid = 0.5 * (lo + hi)
            pos = g(10.0 ** mid) > 0.0          # supply exceeds dissolution: root lies above mid
            return jnp.where(pos, mid, lo), jnp.where(pos, hi, mid)

        top = jnp.log10(jnp.maximum(tmax, 1e-40))
        lo, hi = jax.lax.fori_loop(0, 20, bis, (jnp.asarray(-40.0), top))
        th = jax.lax.stop_gradient(10.0 ** (0.5 * (lo + hi)))
        val, d = jax.jvp(g, (th,), (jnp.ones_like(th),))
        return jnp.clip(th - val / jnp.where(d == 0, -1.0, d), 0.0, 1.0)

    def _front_rate(self, r):
        """Anodic metal-dissolution rate into the front's ion [mol cm^-2 s^-1]."""
        tot = 0.0
        for rx, rj in zip(self.electrode.reactions, r):
            if rx.ox == self.front.ion and rx.red < 0:
                tot = tot + jax.nn.relu(rj)
        return tot

    def _film_len(self, Gamma):
        """Salt film as an equivalent pore length for the front (0 without a shared film)."""
        fm, fr = self.film, self.front
        if fm is None or fr is None or fm.ion != fr.ion:
            return 0.0
        return fm.thickness(Gamma) * 10.0 ** fr.log10_Dp / 10.0 ** fm.log10_Df

    def _percolation_current(self, E, h, Gamma=0.0):
        fr = self.front
        if fr is None or fr.mode != "percolation":
            return 0.0
        z = self.electrode.Z[fr.ion]
        return 96485.33212 * z * fr.c_dep * fr.percolation_rate(E, h, self._film_len(Gamma))

    def _state(self, t, c_surf, program, Gamma=0.0, h=0.0, theta=1.0):
        """(E, rates) at time t: the potential including the iR drop of all currents."""
        E_app = program(t)
        el = self.electrode

        def total(E):
            return (el.current(self._rates(E, c_surf, Gamma, h, theta)) + self.background(E)
                    + self._percolation_current(E, h, Gamma))

        R_s = self.R_s if self.Rs_t is None else jnp.interp(t, self.Rs_t, self.Rs_v)
        g = lambda e: e - E_app + total(e) * R_s

        def newton(_, E):
            val, d = jax.jvp(g, (E,), (jnp.ones_like(E),))
            return E - val / d

        if self.E_bisect_steps:
            # g increases monotonically with E (the current rises with E), so the root
            # lies in E_app +/- E_bracket. Plain Newton from E_app converges slowly on the
            # steep exponential current and left E noisy after 10 iterations, which
            # stalled the Ni20Cr film + front holds (P2.6). Bisection first, then Newton
            # steps that carry the exact derivatives (implicit function theorem).
            def bis(_, lohi):
                lo, hi = lohi
                mid = 0.5 * (lo + hi)
                up = g(mid) < 0.0
                return jnp.where(up, mid, lo), jnp.where(up, hi, mid)

            lo, hi = jax.lax.fori_loop(0, self.E_bisect_steps, bis,
                                       (E_app - self.E_bracket, E_app + self.E_bracket))
            E0 = jax.lax.stop_gradient(0.5 * (lo + hi))
        else:
            E0 = E_app
        E = jax.lax.fori_loop(0, self.E_newton_iters, newton, E0)
        return E, self._rates(E, c_surf, Gamma, h, theta)

    def simulate(self, program, t_end, ts, rtol=1e-6, atol=1e-9, max_steps=200_000, throw=True,
                 adjoint=None, solver="kvaerno5"):
        """solver ("kvaerno5" | "kvaerno3") applies to the film/front/alloy system. Kvaerno5's
        embedded error estimate is poor on the stiff Ni20Cr alloy + front system: with the
        PB-fitted Cr kinetics a 10 ks hold exhausts 3e4 steps at rtol 1e-5, while Kvaerno3
        needs 1.8e3 and gives the same current to 8 digits (P2.6)."""
        if self.film is not None or self.front is not None or self.alloy is not None:
            return self._simulate_states(program, t_end, ts, rtol, atol, max_steps, throw, adjoint,
                                         solver)

        def flux_fn(t, c_surf, prog):
            _, r = self._state(t, c_surf, prog)
            return self.electrode.fluxes(r)

        tr = integrate_outer(self.outer, flux_fn, program, t_end, ts, rtol=rtol, atol=atol,
                             max_steps=max_steps, throw=throw, adjoint=adjoint)
        E, r = jax.vmap(lambda t, cs: self._state(t, cs, program))(tr.t, tr.c_surf)
        n = jnp.array([rx.n for rx in self.electrode.reactions])
        i_rx = 96485.33212 * n[None, :] * r
        i = jnp.sum(i_rx, axis=1) + jax.vmap(self.background)(E)
        E_app = jax.vmap(program)(tr.t)
        return CellResult(t=tr.t, E_app=E_app, E=E, i=i, i_rx=i_rx, c_surf=tr.c_surf,
                          c=tr.c, stats=tr.stats)

    def _simulate_states(self, program, t_end, ts, rtol, atol, max_steps, throw, adjoint,
                         solver="kvaerno5"):
        """Outer diffusion + film inventory Gamma + front depth h as one ODE system."""
        import diffrax
        om, fm, fr, al = self.outer, self.film, self.front, self.alloy
        g = om.grid
        c0 = om.c_bulk[:, None] * jnp.ones((1, g.x.shape[0]))
        scale = jnp.maximum(c0, 1e-12)
        G_scale = 5e-7                   # mol/cm^2 (~0.1 um of K3CrF6)
        h_scale = 1e-5                   # cm (0.1 um)

        if al is not None:
            ga = al.grid
            a0 = al.c0 * jnp.ones(ga.x.shape[0])
        else:
            a0 = jnp.ones(1)

        def rhs(t, y, prog):
            yc, yG, yh, ya = y
            c = yc * scale
            Gamma = jnp.maximum(yG * G_scale, 0.0)
            h = jnp.maximum(yh * h_scale, 0.0)
            if al is not None:
                theta = self._theta_surface(t, c[:, 0], prog, Gamma, h, ya[1] * al.c0)
            else:
                theta = 1.0
            _, r = self._state(t, c[:, 0], prog, Gamma, h, theta)
            N = self.electrode.fluxes(r)
            dG = 0.0
            if fm is not None:
                Np = fm.precipitation(c[fm.ion, 0], Gamma)
                N = N.at[fm.ion].add(-Np)
                dG = Np
            if fr is None:
                dh = 0.0
            elif fr.mode == "percolation":
                E_now, _ = self._state(t, c[:, 0], prog, Gamma, h, theta)
                dh = fr.percolation_rate(E_now, h, self._film_len(Gamma))
                N = N.at[fr.ion].add(fr.c_dep * dh)
            else:
                dh = self._front_rate(r) / fr.c_dep
            F = -om.D[:, None] * (c[:, 1:] - c[:, :-1]) / g.h[None, :]
            Fpad = jnp.concatenate([N[:, None], F, jnp.zeros_like(N)[:, None]], axis=1)
            dc = (-(Fpad[:, 1:] - Fpad[:, :-1]) / g.w[None, :]).at[:, -1].set(0.0)
            if al is not None:
                # surface node is algebraic (theta above); node 1 onwards diffuse
                ca = (ya * al.c0).at[0].set(theta * al.c0)
                Fa = -(10.0 ** al.log10_Ds) * (ca[1:] - ca[:-1]) / ga.h
                Fa = jnp.concatenate([jnp.zeros(1), Fa, jnp.zeros(1)])
                dya = ((-(Fa[1:] - Fa[:-1]) / ga.w).at[0].set(0.0).at[-1].set(0.0)) / al.c0
            else:
                dya = jnp.zeros(1)
            return dc / scale, jnp.asarray(dG) / G_scale, jnp.asarray(dh) / h_scale, dya

        save = jnp.clip(jnp.asarray(ts, dtype=jnp.float64), 0.0, float(t_end))
        y0 = (c0 / scale, jnp.asarray(0.0), jnp.asarray(0.0), a0 / (al.c0 if al is not None else 1.0))
        sol = diffrax.diffeqsolve(
            diffrax.ODETerm(rhs), {"kvaerno5": diffrax.Kvaerno5, "kvaerno3": diffrax.Kvaerno3}[solver](), t0=0.0, t1=float(t_end), dt0=1e-6,
            y0=y0, args=program, saveat=diffrax.SaveAt(ts=save),
            stepsize_controller=diffrax.PIDController(rtol=rtol, atol=atol),
            max_steps=max_steps, throw=throw, **({} if adjoint is None else {"adjoint": adjoint}))
        c = sol.ys[0] * scale
        Gamma = jnp.maximum(sol.ys[1] * G_scale, 0.0)
        h = jnp.maximum(sol.ys[2] * h_scale, 0.0)
        if al is not None:
            theta = jax.vmap(lambda t, cs, G, hh, ya: self._theta_surface(t, cs, program, G, hh, ya[1] * al.c0))(
                sol.ts, c[:, :, 0], Gamma, h, sol.ys[3])
        else:
            theta = jnp.ones_like(h)
        E, r = jax.vmap(lambda t, cs, G, hh, th: self._state(t, cs, program, G, hh, th))(
            sol.ts, c[:, :, 0], Gamma, h, theta)
        n = jnp.array([rx.n for rx in self.electrode.reactions])
        i_rx = 96485.33212 * n[None, :] * r
        i = (jnp.sum(i_rx, axis=1) + jax.vmap(self.background)(E)
             + jax.vmap(self._percolation_current)(E, h, Gamma))
        return CellResult(t=sol.ts, E_app=jax.vmap(program)(sol.ts), E=E, i=i, i_rx=i_rx,
                          c_surf=c[:, :, 0], c=c, stats={**sol.stats, "result": sol.result},
                          Gamma=Gamma if fm is not None else None, h=h if fr is not None else None,
                          theta=theta if al is not None else None)
