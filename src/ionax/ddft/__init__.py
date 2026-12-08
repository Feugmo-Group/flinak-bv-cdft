"""
DDFT (Dynamic Density Functional Theory) — Lian et al. 2016

EDL charging kinetics of ionic liquids with MFMT + MSA + square-well dispersion.
"""

from .core import (
    DDFTState,
    SystemParams,
    GridParams,
    TimeParams,
    compute_grid,
    make_rhs,
    make_rhs_lian2016,
    solve_poisson_thomas,
    mu_msa_1d,
    sw_dispersion_mu,
    wall_dispersion_potential,
)

from .simulator import (
    DDFTSimulator,
    quick_run,
    parameter_sweep,
)

__all__ = [
    'DDFTState',
    'SystemParams',
    'GridParams',
    'TimeParams',
    'compute_grid',
    'make_rhs',
    'make_rhs_lian2016',
    'solve_poisson_thomas',
    'mu_msa_1d',
    'sw_dispersion_mu',
    'wall_dispersion_potential',
    'DDFTSimulator',
    'quick_run',
    'parameter_sweep',
]
