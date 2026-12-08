"""
DDFTSimulator — High-level interface for Lian 2016 EDL charging simulations.

Validates against Lian, Zhao, Liu & Wu (2016), J. Chem. Phys. 145, 204707, Figs 2–4:
  - ρ(z, t) surface (EDL formation dynamics)
  - Equilibrium density profiles
  - Q(t)/e vs t/τ_D: surface charge as a function of dispersion ε

Boundary conditions
-------------------
open_bcs=True  (default for Fig 4):
    Simulate the half-domain [0, L/2].  Left wall at z=0 (no-flux), midplane at
    z=L/2 pinned to ρ_bulk (grand-canonical / reservoir BC).  This allows ions to
    flow in from the bulk and reproduces the non-monotonic Q(t) charge overshoot
    reported in Lian 2016 Fig 4 for ε_ii ≥ 0.5 kT.

open_bcs=False:
    Full domain [0, L] with no-flux walls at both ends.  Total ion number is
    conserved; Q(t) rises monotonically to equilibrium for all ε_ii.
"""

import time as _time
import numpy as np
import jax.numpy as jnp
from typing import Dict, Optional, List

from .core import (
    DDFTState, SystemParams, GridParams, TimeParams,
    compute_grid, make_rhs, solve_poisson_thomas,
)
from .solvers.time_integration import (
    heun_step, integrate, integrate_ab4am4, AB4AM4History,
)


class DDFTSimulator:
    """
    High-level runner for DDFT simulations (Lian 2016 ionic liquid model).

    Parameters
    ----------
    sys_params : SystemParams
        Physical parameters in reduced units.
    grid_params : GridParams, optional
    time_params : TimeParams, optional
    use_warp : bool
        Route esFMT through the Warp GPU kernel (requires warp-lang + CUDA).
    open_bcs : bool
        Use open (grand-canonical) midplane BCs — required to reproduce the
        non-monotonic surface charge reported in Lian 2016 Fig 4.
        When True, the simulation domain is internally halved to [0, L/2]
        with ψ(L/2)=0 and ρ±(L/2)=ρ_bulk.

    Example — reproduce Lian 2016 Fig 4 (Q vs t, one dispersion value)::

        sim = DDFTSimulator(
            SystemParams(lB_star=1.834, rho_bulk=0.29, L=20.0,
                         psi_left=0.3, psi_right=-0.3, epsilon_ii=0.7),
            GridParams(nx=256),
            TimeParams(dt=1e-4, t_final=20.0, save_every=50),
            open_bcs=True,
        )
        results = sim.run(method='ab4am4')
        Q = results['charge']   # shape (n_saved,)
        t = results['times']    # shape (n_saved,)
    """

    def __init__(
        self,
        sys_params: SystemParams,
        grid_params: Optional[GridParams] = None,
        time_params: Optional[TimeParams] = None,
        use_warp: bool = False,
        open_bcs: bool = False,
        equilibrium_init: bool = False,
    ):
        self.open_bcs = open_bcs
        self.equilibrium_init = equilibrium_init
        self.grid_p = grid_params or GridParams()
        self.time_p = time_params or TimeParams()
        self._use_warp = use_warp

        if open_bcs:
            # Half-domain: electrode at z=0, reservoir at z=L/2 (ψ=0, ρ=ρ_bulk)
            sys_params = sys_params._replace(
                L=sys_params.L / 2.0,
                psi_right=0.0,
            )

        self.sys = sys_params
        self.grid_data = compute_grid(self.sys, self.grid_p)
        self.rhs_fn = make_rhs(
            self.sys, self.grid_data,
            use_warp=use_warp,
            open_bcs=open_bcs,
        )
        # Zero-voltage rhs for equilibrium pre-relaxation (Lian 2016 paper protocol)
        if equilibrium_init:
            sys_zero = self.sys._replace(psi_left=0.0, psi_right=0.0)
            self._rhs_zero_V = make_rhs(
                sys_zero, self.grid_data,
                use_warp=use_warp,
                open_bcs=open_bcs,
            )
        else:
            self._rhs_zero_V = None

    def initial_state(self, apply_voltage: bool = True) -> DDFTState:
        """
        Uniform bulk density with step-voltage boundary conditions.

        For open BCs the last grid point (midplane) starts at ρ_bulk and is
        kept there by the reservoir BC.
        """
        nx = self.grid_data['nx']
        dx = self.grid_data['dx']
        sigma_r = self.sys.sigma
        rho_bulk = self.sys.rho_bulk
        x = self.grid_data['x']

        # Density is zero in the hard-wall exclusion zone (z < R = σ/2) so
        # log(ρ/ρ_bulk) is well-defined at z=R without a large discontinuity.
        phys_mask = x >= sigma_r / 2.0
        rho_init = jnp.where(phys_mask, rho_bulk, 1e-15)

        rho_plus = rho_init
        rho_minus = rho_init

        if apply_voltage:
            psi0 = jnp.linspace(self.sys.psi_left, self.sys.psi_right, nx)
        else:
            psi0 = jnp.zeros(nx)

        return DDFTState(rho_plus, rho_minus, psi0, 0.0)

    def run(
        self,
        method: str = 'ab4am4',
        verbose: bool = True,
        picard_maxiter: int = 3,
    ) -> Dict:
        """
        Run the DDFT simulation.

        Parameters
        ----------
        method : str
            Time integrator: ``'ab4am4'`` (default), ``'heun'``, ``'rk4'``,
            ``'euler'``, ``'cn'``.
        verbose : bool
            Print progress.
        picard_maxiter : int
            Picard iterations in AM4 corrector (default 3).

        Returns
        -------
        dict with keys:
            times, rho_plus, rho_minus, psi, charge, x, n_steps, method
        """
        bc_label = "open (reservoir)" if self.open_bcs else "closed (no-flux)"
        if verbose:
            print("=" * 60)
            print(f"DDFT: L={self.sys.L:.1f}σ, ρ*={self.sys.rho_bulk:.3f}, "
                  f"ε_ii={self.sys.epsilon_ii:.2f} kT, "
                  f"ψ₀={self.sys.psi_left:.2f} kT/e")
            print(f"Grid: nx={self.grid_p.nx}, dx={self.grid_data['dx']:.4f}σ")
            print(f"Time: dt={self.time_p.dt:.2e}, t_f={self.time_p.t_final:.1f}τ_D")
            print(f"Method: {method}  |  BC: {bc_label}")
            print("-" * 60)

        t0 = _time.time()

        if self.equilibrium_init:
            # Paper protocol (Lian 2016): relax to V=0 equilibrium before applying voltage.
            # Run DDFT at ψ=0 for t_equil = t_final until density converges, then switch on V.
            if verbose:
                print("Pre-relaxing to V=0 equilibrium (paper protocol)...")
            state_bulk = self.initial_state(apply_voltage=False)
            equil_tp = self.time_p._replace(t_final=self.time_p.t_final)
            equil_res = integrate_ab4am4(
                state_bulk, self._rhs_zero_V, equil_tp,
                picard_maxiter=picard_maxiter,
                verbose=False,
            )
            # Use final equilibrated density + apply voltage potential as starting point
            rho_p_eq = equil_res['rho_plus'][-1]
            rho_m_eq = equil_res['rho_minus'][-1]
            nx = self.grid_data['nx']
            psi0 = jnp.linspace(self.sys.psi_left, self.sys.psi_right, nx)
            state0 = DDFTState(rho_p_eq, rho_m_eq, psi0, 0.0)
            if verbose:
                print("V=0 equilibrium reached — now applying voltage.")
        else:
            state0 = self.initial_state(apply_voltage=True)

        if method == 'ab4am4':
            results = integrate_ab4am4(
                state0, self.rhs_fn, self.time_p,
                picard_maxiter=picard_maxiter,
                verbose=verbose,
            )
        else:
            results = integrate(
                state0, self.rhs_fn, self.time_p,
                method=method, verbose=verbose,
            )

        elapsed = _time.time() - t0
        if verbose:
            print("-" * 60)
            print(f"Done in {elapsed:.1f}s — {results['n_steps']} steps")

        results['x'] = np.array(self.grid_data['x'])
        results['charge'] = self._surface_charge(results)
        return results

    def _surface_charge(self, results: Dict) -> np.ndarray:
        """
        Electrode surface charge Q(t)/e = ∫ (ρ− − ρ+) dz over the left half.

        For open BCs the domain IS the left half [0, L/2], so integrate all nx
        points.  For closed BCs the domain is [0, L]; integrate only [:nx//2].
        """
        dx = self.grid_data['dx']
        nx = self.grid_data['nx']
        n_int = nx if self.open_bcs else nx // 2
        Q = []
        for i in range(len(results['times'])):
            rho_diff = results['rho_minus'][i] - results['rho_plus'][i]
            Q.append(float(np.trapezoid(rho_diff[:n_int], dx=dx)))
        return np.array(Q)


# =============================================================================
# Convenience functions
# =============================================================================

def quick_run(
    L: float = 20.0,
    nx: int = 256,
    psi_left: float = 0.3,
    rho_bulk: float = 0.29,
    lB_star: float = 1.834,
    epsilon_ii: float = 0.0,
    t_final: float = 20.0,
    dt: float = 5e-4,
    method: str = 'ab4am4',
    open_bcs: bool = True,
    verbose: bool = True,
) -> Dict:
    """
    Quick DDFT run with minimal boilerplate (EMI-TFSI defaults from Lian 2016).

    Example::

        results = quick_run(epsilon_ii=0.7, t_final=20.0)
    """
    sys = SystemParams(
        lB_star=lB_star, rho_bulk=rho_bulk, L=L,
        psi_left=psi_left, psi_right=-psi_left,
        epsilon_ii=epsilon_ii,
    )
    sim = DDFTSimulator(
        sys, GridParams(nx=nx), TimeParams(dt=dt, t_final=t_final),
        open_bcs=open_bcs,
    )
    return sim.run(method=method, verbose=verbose)


def parameter_sweep(
    param_name: str,
    param_values: List[float],
    base_params: Optional[SystemParams] = None,
    grid_params: Optional[GridParams] = None,
    time_params: Optional[TimeParams] = None,
    method: str = 'ab4am4',
    open_bcs: bool = True,
    verbose: bool = True,
) -> List[Dict]:
    """
    Sweep a single SystemParams field (e.g. ``epsilon_ii`` or ``psi_left``).

    Example (reproduce Lian 2016 Fig 4)::

        results = parameter_sweep(
            'epsilon_ii', [0.0, 0.1, 0.3, 0.5, 0.7],
            time_params=TimeParams(dt=5e-4, t_final=20.0),
            open_bcs=True,
        )
    """
    base = base_params or SystemParams(
        lB_star=1.834, rho_bulk=0.29, L=20.0,
        psi_left=0.3, psi_right=-0.3,
    )
    all_results = []
    for value in param_values:
        if verbose:
            print(f"\n{param_name} = {value}")
        new_sys = base._replace(**{param_name: value})
        sim = DDFTSimulator(new_sys, grid_params, time_params, open_bcs=open_bcs)
        res = sim.run(method=method, verbose=verbose)
        res['param_value'] = value
        all_results.append(res)
    return all_results


__all__ = ['DDFTSimulator', 'quick_run', 'parameter_sweep']
