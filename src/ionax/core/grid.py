"""Grid and State Management"""

import jax.numpy as jnp
from typing import NamedTuple
import jax
jax.config.update("jax_enable_x64", True)

class Grid(NamedTuple):
    x: jnp.ndarray
    dx: float
    nx: int
    L: float

def create_grid(L: float, nx: int) -> Grid:
    x = jnp.linspace(0, L, nx)
    dx = L / (nx - 1) if nx > 1 else L
    return Grid(x=x, dx=dx, nx=nx, L=L)

class Species(NamedTuple):
    name: str
    z: int
    sigma: float
    D: float
    mass: float = 1.0

class SystemState(NamedTuple):
    rho: jnp.ndarray
    psi: jnp.ndarray
    mu_ex: jnp.ndarray
    time: float

class BinaryState(NamedTuple):
    rho_plus: jnp.ndarray
    rho_minus: jnp.ndarray
    psi: jnp.ndarray
    time: float

class DDFTState(NamedTuple):
    rho_plus: jnp.ndarray
    rho_minus: jnp.ndarray
    psi: jnp.ndarray
    time: float

class SimulationParams(NamedTuple):
    T: float = 300.0
    eps_r: float = 25.0
    sigma: float = 1.0
    valence: int = 1
    rho_bulk: float = 0.125
    D: float = 1.0
    L: float = 24.0
    nx: int = 200
    psi_left: float = 10.0
    psi_right: float = -10.0
    bc_type: str = "dirichlet"
    lB_star: float = 1.834
    include_hs: bool = True
    include_msa: bool = True
    dt: float = 0.05
    t_final: float = 20.0
    tol: float = 1e-8
    max_iter: int = 1000

class BoundaryConditions(NamedTuple):
    psi_left: float = 0.0
    psi_right: float = 0.0
    psi_type: str = "dirichlet"

class SimulationResult(NamedTuple):
    times: jnp.ndarray
    x: jnp.ndarray
    rho_plus: jnp.ndarray
    rho_minus: jnp.ndarray
    psi: jnp.ndarray
    charge: jnp.ndarray
    params: SimulationParams
    lambda_D: float = 1.0
    tau_RC: float = 1.0
