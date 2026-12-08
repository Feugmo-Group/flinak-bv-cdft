"""
Time Integration Solvers for DDFT

Multiple time stepping methods with varying stability and accuracy:
- Explicit Euler (1st order, conditionally stable)
- Implicit Euler (1st order, unconditionally stable)
- Crank-Nicolson (2nd order, unconditionally stable)
- BDF methods (multi-step implicit)
- Adaptive time stepping

All methods support JAX JIT compilation and auto-differentiation.
"""

import jax
import jax.numpy as jnp
from jax import jit, vmap, lax
from jax.scipy.linalg import solve
import numpy as np
from typing import Callable, Tuple, Dict, Optional, NamedTuple, List
from functools import partial
import equinox as eqx

from ..core import DDFTState, SystemParams, GridParams, TimeParams


# =============================================================================
# Explicit Methods
# =============================================================================

@partial(jit, static_argnums=(1,))
def explicit_euler_step(state: DDFTState, rhs_fn: Callable, 
                        dt: float) -> DDFTState:
    """
    Forward Euler time step.
    
    y_{n+1} = y_n + dt * f(y_n)
    
    First order, O(dt) local error.
    Stability: dt < dx² / (2D) for diffusion.
    """
    drho_plus, drho_minus, psi = rhs_fn(state)
    
    rho_plus_new = state.rho_plus + dt * drho_plus
    rho_minus_new = state.rho_minus + dt * drho_minus
    
    # Ensure positivity
    rho_plus_new = jnp.maximum(rho_plus_new, 1e-15)
    rho_minus_new = jnp.maximum(rho_minus_new, 1e-15)
    
    return DDFTState(rho_plus_new, rho_minus_new, psi, state.time + dt)


@partial(jit, static_argnums=(1,))
def heun_step(state: DDFTState, rhs_fn: Callable, dt: float) -> DDFTState:
    """
    Heun's method (improved Euler, RK2).
    
    k1 = f(y_n)
    k2 = f(y_n + dt * k1)
    y_{n+1} = y_n + dt/2 * (k1 + k2)
    
    Second order, O(dt²) local error.
    """
    # First stage
    k1_plus, k1_minus, _ = rhs_fn(state)
    
    state_pred = DDFTState(
        jnp.maximum(state.rho_plus + dt * k1_plus, 1e-15),
        jnp.maximum(state.rho_minus + dt * k1_minus, 1e-15),
        state.psi,
        state.time + dt
    )
    
    # Second stage
    k2_plus, k2_minus, psi = rhs_fn(state_pred)
    
    rho_plus_new = state.rho_plus + 0.5 * dt * (k1_plus + k2_plus)
    rho_minus_new = state.rho_minus + 0.5 * dt * (k1_minus + k2_minus)
    
    return DDFTState(
        jnp.maximum(rho_plus_new, 1e-15),
        jnp.maximum(rho_minus_new, 1e-15),
        psi,
        state.time + dt
    )


@partial(jit, static_argnums=(1,))
def rk4_step(state: DDFTState, rhs_fn: Callable, dt: float) -> DDFTState:
    """
    Classical 4th-order Runge-Kutta.
    
    k1 = f(y_n)
    k2 = f(y_n + dt/2 * k1)
    k3 = f(y_n + dt/2 * k2)
    k4 = f(y_n + dt * k3)
    y_{n+1} = y_n + dt/6 * (k1 + 2*k2 + 2*k3 + k4)
    
    Fourth order, O(dt⁴) local error.
    """
    rho_bulk = 0.125  # Should be passed as parameter
    max_rho = 10.0 * rho_bulk  # Maximum allowed density
    min_rho = 1e-10
    
    def make_state(rho_p, rho_m, t):
        # Clip densities to physical range
        rho_p = jnp.clip(rho_p, min_rho, max_rho)
        rho_m = jnp.clip(rho_m, min_rho, max_rho)
        return DDFTState(rho_p, rho_m, state.psi, t)
    
    # k1
    k1_p, k1_m, _ = rhs_fn(state)
    
    # Limit rate of change
    max_drho = 10.0 * rho_bulk / dt
    k1_p = jnp.clip(k1_p, -max_drho, max_drho)
    k1_m = jnp.clip(k1_m, -max_drho, max_drho)
    
    # k2
    s2 = make_state(state.rho_plus + 0.5*dt*k1_p,
                    state.rho_minus + 0.5*dt*k1_m,
                    state.time + 0.5*dt)
    k2_p, k2_m, _ = rhs_fn(s2)
    k2_p = jnp.clip(k2_p, -max_drho, max_drho)
    k2_m = jnp.clip(k2_m, -max_drho, max_drho)
    
    # k3
    s3 = make_state(state.rho_plus + 0.5*dt*k2_p,
                    state.rho_minus + 0.5*dt*k2_m,
                    state.time + 0.5*dt)
    k3_p, k3_m, _ = rhs_fn(s3)
    k3_p = jnp.clip(k3_p, -max_drho, max_drho)
    k3_m = jnp.clip(k3_m, -max_drho, max_drho)
    
    # k4
    s4 = make_state(state.rho_plus + dt*k3_p,
                    state.rho_minus + dt*k3_m,
                    state.time + dt)
    k4_p, k4_m, psi = rhs_fn(s4)
    k4_p = jnp.clip(k4_p, -max_drho, max_drho)
    k4_m = jnp.clip(k4_m, -max_drho, max_drho)
    
    # Combine
    rho_plus_new = state.rho_plus + dt/6 * (k1_p + 2*k2_p + 2*k3_p + k4_p)
    rho_minus_new = state.rho_minus + dt/6 * (k1_m + 2*k2_m + 2*k3_m + k4_m)
    
    # Final clipping
    rho_plus_new = jnp.clip(rho_plus_new, min_rho, max_rho)
    rho_minus_new = jnp.clip(rho_minus_new, min_rho, max_rho)
    
    return DDFTState(rho_plus_new, rho_minus_new, psi, state.time + dt)


# =============================================================================
# Implicit Methods
# =============================================================================

def make_implicit_euler_solver(rhs_fn: Callable, dx: float,
                               max_iter: int = 20, tol: float = 1e-8) -> Callable:
    """
    Create implicit Euler solver using fixed-point iteration.
    
    y_{n+1} = y_n + dt * f(y_{n+1})
    
    Unconditionally stable for stiff problems.
    """
    
    @jit
    def implicit_euler_step(state: DDFTState, dt: float) -> DDFTState:
        """Implicit Euler with fixed-point iteration."""
        
        def iteration_body(carry):
            rho_p, rho_m, psi, converged, i = carry
            
            s = DDFTState(rho_p, rho_m, psi, state.time + dt)
            drho_p, drho_m, psi_new = rhs_fn(s)
            
            rho_p_new = state.rho_plus + dt * drho_p
            rho_m_new = state.rho_minus + dt * drho_m
            
            rho_p_new = jnp.maximum(rho_p_new, 1e-15)
            rho_m_new = jnp.maximum(rho_m_new, 1e-15)
            
            # Check convergence
            err = jnp.max(jnp.abs(rho_p_new - rho_p)) + jnp.max(jnp.abs(rho_m_new - rho_m))
            converged = err < tol
            
            return (rho_p_new, rho_m_new, psi_new, converged, i + 1)
        
        def cond_fn(carry):
            _, _, _, converged, i = carry
            return jnp.logical_and(~converged, i < max_iter)
        
        # Initial guess: explicit Euler
        drho_p, drho_m, psi = rhs_fn(state)
        rho_p_init = jnp.maximum(state.rho_plus + dt * drho_p, 1e-15)
        rho_m_init = jnp.maximum(state.rho_minus + dt * drho_m, 1e-15)
        
        # Iterate
        rho_p_final, rho_m_final, psi_final, _, _ = lax.while_loop(
            cond_fn, iteration_body,
            (rho_p_init, rho_m_init, psi, False, 0)
        )
        
        return DDFTState(rho_p_final, rho_m_final, psi_final, state.time + dt)
    
    return implicit_euler_step


def make_crank_nicolson_solver(rhs_fn: Callable, dx: float,
                               max_iter: int = 20, tol: float = 1e-8) -> Callable:
    """
    Create Crank-Nicolson solver.
    
    y_{n+1} = y_n + dt/2 * (f(y_n) + f(y_{n+1}))
    
    Second-order, unconditionally stable, A-stable.
    """
    
    @jit
    def cn_step(state: DDFTState, dt: float) -> DDFTState:
        """Crank-Nicolson with fixed-point iteration."""
        
        # Explicit part
        drho_p_n, drho_m_n, _ = rhs_fn(state)
        
        def iteration_body(carry):
            rho_p, rho_m, psi, converged, i = carry
            
            s = DDFTState(rho_p, rho_m, psi, state.time + dt)
            drho_p_np1, drho_m_np1, psi_new = rhs_fn(s)
            
            # CN update
            rho_p_new = state.rho_plus + 0.5 * dt * (drho_p_n + drho_p_np1)
            rho_m_new = state.rho_minus + 0.5 * dt * (drho_m_n + drho_m_np1)
            
            rho_p_new = jnp.maximum(rho_p_new, 1e-15)
            rho_m_new = jnp.maximum(rho_m_new, 1e-15)
            
            err = jnp.max(jnp.abs(rho_p_new - rho_p)) + jnp.max(jnp.abs(rho_m_new - rho_m))
            converged = err < tol
            
            return (rho_p_new, rho_m_new, psi_new, converged, i + 1)
        
        def cond_fn(carry):
            _, _, _, converged, i = carry
            return jnp.logical_and(~converged, i < max_iter)
        
        # Initial guess
        rho_p_init = jnp.maximum(state.rho_plus + dt * drho_p_n, 1e-15)
        rho_m_init = jnp.maximum(state.rho_minus + dt * drho_m_n, 1e-15)
        _, _, psi_init = rhs_fn(state)
        
        rho_p_final, rho_m_final, psi_final, _, _ = lax.while_loop(
            cond_fn, iteration_body,
            (rho_p_init, rho_m_init, psi_init, False, 0)
        )
        
        return DDFTState(rho_p_final, rho_m_final, psi_final, state.time + dt)
    
    return cn_step


# =============================================================================
# BDF Methods
# =============================================================================

class BDFSolver(eqx.Module):
    """
    Backward Differentiation Formula (BDF) solver.
    
    BDF-1: Implicit Euler (A-stable)
    BDF-2: y_{n+1} = 4/3 y_n - 1/3 y_{n-1} + 2/3 dt f(y_{n+1}) (A-stable)
    
    Good for stiff problems.
    """
    order: int
    max_iter: int
    tol: float
    
    def __init__(self, order: int = 2, max_iter: int = 20, tol: float = 1e-8):
        self.order = min(order, 2)  # Currently support up to BDF-2
        self.max_iter = max_iter
        self.tol = tol
    
    def step_bdf1(self, state: DDFTState, rhs_fn: Callable, 
                  dt: float) -> DDFTState:
        """BDF-1 (Implicit Euler)."""
        return make_implicit_euler_solver(rhs_fn, 0.1, self.max_iter, self.tol)(state, dt)
    
    def step_bdf2(self, state: DDFTState, state_prev: DDFTState,
                  rhs_fn: Callable, dt: float) -> DDFTState:
        """BDF-2 method."""
        
        @jit
        def bdf2_iteration(carry):
            rho_p, rho_m, psi, converged, i = carry
            
            s = DDFTState(rho_p, rho_m, psi, state.time + dt)
            drho_p, drho_m, psi_new = rhs_fn(s)
            
            # BDF-2 formula
            rho_p_new = 4/3 * state.rho_plus - 1/3 * state_prev.rho_plus + 2/3 * dt * drho_p
            rho_m_new = 4/3 * state.rho_minus - 1/3 * state_prev.rho_minus + 2/3 * dt * drho_m
            
            rho_p_new = jnp.maximum(rho_p_new, 1e-15)
            rho_m_new = jnp.maximum(rho_m_new, 1e-15)
            
            err = jnp.max(jnp.abs(rho_p_new - rho_p)) + jnp.max(jnp.abs(rho_m_new - rho_m))
            converged = err < self.tol
            
            return (rho_p_new, rho_m_new, psi_new, converged, i + 1)
        
        def cond_fn(carry):
            _, _, _, converged, i = carry
            return jnp.logical_and(~converged, i < self.max_iter)
        
        # Initial guess from extrapolation
        rho_p_init = 2 * state.rho_plus - state_prev.rho_plus
        rho_m_init = 2 * state.rho_minus - state_prev.rho_minus
        
        rho_p_init = jnp.maximum(rho_p_init, 1e-15)
        rho_m_init = jnp.maximum(rho_m_init, 1e-15)
        
        rho_p_final, rho_m_final, psi_final, _, _ = lax.while_loop(
            cond_fn, bdf2_iteration,
            (rho_p_init, rho_m_init, state.psi, False, 0)
        )
        
        return DDFTState(rho_p_final, rho_m_final, psi_final, state.time + dt)


# =============================================================================
# Adaptive Time Stepping
# =============================================================================

class AdaptiveTimeStepper(eqx.Module):
    """
    Adaptive time stepping using embedded RK methods.
    
    Uses RK4(5) or Dormand-Prince for error estimation.
    """
    rtol: float
    atol: float
    dt_min: float
    dt_max: float
    safety: float
    
    def __init__(self, rtol: float = 1e-4, atol: float = 1e-6,
                 dt_min: float = 1e-8, dt_max: float = 0.1,
                 safety: float = 0.9):
        self.rtol = rtol
        self.atol = atol
        self.dt_min = dt_min
        self.dt_max = dt_max
        self.safety = safety
    
    @partial(jit, static_argnums=(0, 2))
    def step(self, state: DDFTState, rhs_fn: Callable, 
             dt: float) -> Tuple[DDFTState, float, bool]:
        """
        Take adaptive step using RK4 with RK5 error estimate.
        
        Returns:
            (new_state, new_dt, accepted)
        """
        # RK4 step
        state_4 = rk4_step(state, rhs_fn, dt)
        
        # Two half steps for error estimate
        state_half = rk4_step(state, rhs_fn, dt/2)
        state_5 = rk4_step(state_half, rhs_fn, dt/2)
        
        # Error estimate (Richardson extrapolation)
        err_plus = jnp.abs(state_5.rho_plus - state_4.rho_plus)
        err_minus = jnp.abs(state_5.rho_minus - state_4.rho_minus)
        
        # Scale by tolerance
        scale_plus = self.atol + self.rtol * jnp.maximum(
            jnp.abs(state.rho_plus), jnp.abs(state_4.rho_plus)
        )
        scale_minus = self.atol + self.rtol * jnp.maximum(
            jnp.abs(state.rho_minus), jnp.abs(state_4.rho_minus)
        )
        
        err_scaled = jnp.maximum(
            jnp.max(err_plus / scale_plus),
            jnp.max(err_minus / scale_minus)
        )
        
        # Accept/reject and compute new dt
        accepted = err_scaled <= 1.0
        
        # Optimal step size factor
        factor = jnp.where(
            err_scaled > 0,
            self.safety * err_scaled**(-0.2),
            2.0
        )
        factor = jnp.clip(factor, 0.1, 5.0)
        
        dt_new = jnp.clip(dt * factor, self.dt_min, self.dt_max)
        
        # Use Richardson-extrapolated result if accepted
        state_new = DDFTState(
            jnp.where(accepted, (16*state_5.rho_plus - state_4.rho_plus)/15, state.rho_plus),
            jnp.where(accepted, (16*state_5.rho_minus - state_4.rho_minus)/15, state.rho_minus),
            state_5.psi,
            jnp.where(accepted, state.time + dt, state.time)
        )
        
        return state_new, dt_new, accepted


# =============================================================================
# Time Integration Loop
# =============================================================================

def integrate(state0: DDFTState, rhs_fn: Callable, time_params: TimeParams,
              method: str = 'rk4', return_all: bool = True,
              verbose: bool = True) -> Dict:
    """
    Integrate DDFT equations over time.
    
    Args:
        state0: Initial state
        rhs_fn: RHS function
        time_params: Time integration parameters
        method: 'euler', 'heun', 'rk4', 'implicit', 'cn', 'adaptive'
        return_all: Return all saved states or just final
        verbose: Print progress
        
    Returns:
        Dictionary with results
    """
    dt = time_params.dt
    t_final = time_params.t_final
    save_every = time_params.save_every
    
    # Select stepper
    if method == 'euler':
        step_fn = lambda s, d: explicit_euler_step(s, rhs_fn, d)
    elif method == 'heun':
        step_fn = lambda s, d: heun_step(s, rhs_fn, d)
    elif method == 'rk4':
        step_fn = lambda s, d: rk4_step(s, rhs_fn, d)
    elif method == 'implicit':
        impl_solver = make_implicit_euler_solver(rhs_fn, 0.1)
        step_fn = lambda s, d: impl_solver(s, d)
    elif method == 'cn':
        cn_solver = make_crank_nicolson_solver(rhs_fn, 0.1)
        step_fn = lambda s, d: cn_solver(s, d)
    elif method == 'adaptive':
        adaptive = AdaptiveTimeStepper(
            rtol=time_params.rtol, atol=time_params.atol,
            dt_min=time_params.dt_min, dt_max=time_params.dt_max
        )
    else:
        raise ValueError(f"Unknown method: {method}")
    
    # Storage
    states = [state0]
    times = [state0.time]
    
    state = state0
    n_steps = 0
    
    if method == 'adaptive':
        # Adaptive time stepping loop
        while state.time < t_final:
            state_new, dt, accepted = adaptive.step(state, rhs_fn, dt)
            
            if accepted:
                state = state_new
                n_steps += 1
                
                if n_steps % save_every == 0:
                    states.append(state)
                    times.append(state.time)
                    
                    if verbose:
                        print(f"  t = {state.time:.4f}, dt = {dt:.2e}")
    else:
        # Fixed time step loop
        n_total = int(t_final / dt)
        
        for i in range(n_total):
            state = step_fn(state, dt)
            n_steps += 1
            
            if n_steps % save_every == 0:
                states.append(state)
                times.append(float(state.time))
                
                if verbose and n_steps % (10 * save_every) == 0:
                    print(f"  Step {n_steps}/{n_total}, t = {state.time:.4f}")
    
    # Convert to arrays
    rho_plus = np.array([s.rho_plus for s in states])
    rho_minus = np.array([s.rho_minus for s in states])
    psi = np.array([s.psi for s in states])
    times = np.array(times)
    
    return {
        'times': times,
        'rho_plus': rho_plus,
        'rho_minus': rho_minus,
        'psi': psi,
        'n_steps': n_steps,
        'method': method,
    }


# =============================================================================
# Parallel Integration (pmap)
# =============================================================================

def integrate_parallel(states0: List[DDFTState], rhs_fn: Callable,
                       time_params: TimeParams, method: str = 'rk4') -> List[Dict]:
    """
    Integrate multiple initial conditions in parallel using pmap.
    
    Useful for parameter sweeps or ensemble simulations.
    """
    n_devices = jax.local_device_count()
    n_states = len(states0)
    
    # Pad to multiple of n_devices
    n_pad = (n_devices - n_states % n_devices) % n_devices
    states_padded = states0 + [states0[-1]] * n_pad
    
    # Reshape for pmap: (n_devices, batch_per_device, ...)
    batch_size = len(states_padded) // n_devices
    
    # Create batched step function
    if method == 'rk4':
        @jit
        def step_batch(states, dt):
            return vmap(lambda s: rk4_step(s, rhs_fn, dt))(states)
    
    # Note: Full pmap implementation would require more restructuring
    # For now, use vmap for vectorization
    
    results = []
    for s0 in states0:
        result = integrate(s0, rhs_fn, time_params, method=method, verbose=False)
        results.append(result)
    
    return results


# =============================================================================
# Adams-Bashforth 4 / Adams-Moulton 4 Predictor-Corrector (Lian 2016 Eqs 17-18)
# =============================================================================

class AB4AM4History(NamedTuple):
    """
    Ring buffer of the three most-recent RHS evaluations needed by AB4+AM4.

    Ordering: index 0 = k (most recent), 1 = k-1, 2 = k-2, 3 = k-3.
    Each element is a tuple (drho_plus, drho_minus).
    """
    M0: Tuple  # M_k   (most recent)
    M1: Tuple  # M_{k-1}
    M2: Tuple  # M_{k-2}
    M3: Tuple  # M_{k-3}


def ab4am4_startup(
    state0: DDFTState,
    rhs_fn: Callable,
    dt: float,
) -> Tuple[DDFTState, "AB4AM4History"]:
    """
    Bootstrap the AB4/AM4 method with 3 Heun steps to build the history buffer.

    Returns the state after 3 steps plus the history needed for the first AB4
    predictor.
    """
    def _rhs(s):
        dp, dm, _ = rhs_fn(s)
        return (dp, dm)

    M0 = _rhs(state0)
    s1 = heun_step(state0, rhs_fn, dt)
    M1 = _rhs(s1)
    s2 = heun_step(s1, rhs_fn, dt)
    M2 = _rhs(s2)
    s3 = heun_step(s2, rhs_fn, dt)
    M3 = _rhs(s3)

    # History at step k=3: M0=M_3, M1=M_2, M2=M_1, M3=M_0
    history = AB4AM4History(M0=M3, M1=M2, M2=M1, M3=M0)
    return s3, history


def ab4am4_step(
    state: DDFTState,
    history: "AB4AM4History",
    rhs_fn: Callable,
    dt: float,
    picard_maxiter: int = 5,
    picard_tol: float = 1e-10,
) -> Tuple[DDFTState, "AB4AM4History"]:
    """
    One AB4/AM4 predictor-corrector step (Lian 2016 Eqs 17-18).

    AB4 predictor (explicit, 4th-order Adams-Bashforth):
        ρ_pred = ρ_k + dt/24 * (55 M_k - 59 M_{k-1} + 37 M_{k-2} - 9 M_{k-3})

    AM4 corrector (implicit, 4th-order Adams-Moulton, fixed-point iterations):
        ρ_{k+1} = ρ_k + dt/24 * (9 M_{k+1} + 19 M_k - 5 M_{k-1} + M_{k-2})

    Returns updated state and the shifted history buffer.
    """
    M0_p, M0_m = history.M0
    M1_p, M1_m = history.M1
    M2_p, M2_m = history.M2
    M3_p, M3_m = history.M3

    # AB4 predictor
    rho_p_pred = state.rho_plus + dt / 24.0 * (
        55.0 * M0_p - 59.0 * M1_p + 37.0 * M2_p - 9.0 * M3_p
    )
    rho_m_pred = state.rho_minus + dt / 24.0 * (
        55.0 * M0_m - 59.0 * M1_m + 37.0 * M2_m - 9.0 * M3_m
    )
    rho_p_pred = jnp.maximum(rho_p_pred, 1e-15)
    rho_m_pred = jnp.maximum(rho_m_pred, 1e-15)

    # AM4 corrector (Picard / fixed-point iteration)
    rho_p_new = rho_p_pred
    rho_m_new = rho_m_pred
    psi_new = state.psi

    for _ in range(picard_maxiter):
        s_pred = DDFTState(rho_p_new, rho_m_new, psi_new, state.time + dt)
        M_new_p, M_new_m, psi_new = rhs_fn(s_pred)

        rho_p_corr = state.rho_plus + dt / 24.0 * (
            9.0 * M_new_p + 19.0 * M0_p - 5.0 * M1_p + M2_p
        )
        rho_m_corr = state.rho_minus + dt / 24.0 * (
            9.0 * M_new_m + 19.0 * M0_m - 5.0 * M1_m + M2_m
        )
        rho_p_corr = jnp.maximum(rho_p_corr, 1e-15)
        rho_m_corr = jnp.maximum(rho_m_corr, 1e-15)

        err = (
            jnp.max(jnp.abs(rho_p_corr - rho_p_new))
            + jnp.max(jnp.abs(rho_m_corr - rho_m_new))
        )
        rho_p_new = rho_p_corr
        rho_m_new = rho_m_corr
        if float(err) < picard_tol:
            break

    # Re-evaluate M at the accepted solution
    s_final = DDFTState(rho_p_new, rho_m_new, psi_new, state.time + dt)
    M_final_p, M_final_m, psi_final = rhs_fn(s_final)

    new_history = AB4AM4History(
        M0=(M_final_p, M_final_m),
        M1=history.M0,
        M2=history.M1,
        M3=history.M2,
    )
    return DDFTState(rho_p_new, rho_m_new, psi_final, state.time + dt), new_history


def integrate_ab4am4(
    state0: DDFTState,
    rhs_fn: Callable,
    time_params: "TimeParams",
    picard_maxiter: int = 5,
    picard_tol: float = 1e-10,
    verbose: bool = True,
) -> Dict:
    """
    Integrate using the AB4/AM4 predictor-corrector (Lian 2016).

    The first 3 steps use Heun as a startup method; AB4/AM4 takes over afterward.
    """
    dt = time_params.dt
    t_final = time_params.t_final
    save_every = time_params.save_every

    # Startup
    state, history = ab4am4_startup(state0, rhs_fn, dt)

    states = [state0, state]   # save t=0 and t=3*dt
    times = [float(state0.time), float(state.time)]

    n_startup = 3
    n_total = int(t_final / dt)
    n_steps = n_startup

    for i in range(n_total - n_startup):
        state, history = ab4am4_step(state, history, rhs_fn, dt,
                                     picard_maxiter=picard_maxiter,
                                     picard_tol=picard_tol)
        n_steps += 1

        if n_steps % save_every == 0:
            states.append(state)
            times.append(float(state.time))
            if verbose and n_steps % (10 * save_every) == 0:
                print(f"  Step {n_steps}/{n_total}, t = {state.time:.4f}")

    rho_plus = np.array([s.rho_plus for s in states])
    rho_minus = np.array([s.rho_minus for s in states])
    psi = np.array([s.psi for s in states])
    times_arr = np.array(times)

    return {
        'times': times_arr,
        'rho_plus': rho_plus,
        'rho_minus': rho_minus,
        'psi': psi,
        'n_steps': n_steps,
        'method': 'ab4am4',
    }


# =============================================================================
# Export
# =============================================================================

__all__ = [
    'explicit_euler_step',
    'heun_step',
    'rk4_step',
    'make_implicit_euler_solver',
    'make_crank_nicolson_solver',
    'BDFSolver',
    'AdaptiveTimeStepper',
    'integrate',
    'integrate_parallel',
    'AB4AM4History',
    'ab4am4_startup',
    'ab4am4_step',
    'integrate_ab4am4',
]
