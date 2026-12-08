"""
Solver registry: select a solver by name from config or CLI.
"""

from typing import Any, Dict, Optional, Tuple, Type

from ionax.core.state import Grid, Species
from ionax.cdft.fmt import FMTVariant
from ionax.solvers.base import AbstractEquilibriumSolver, SolverConfig
from ionax.solvers.gummel import GummelSolver
from ionax.solvers.picard import PicardEquilibriumSolver, PeriodicNKSolver

# Register solvers here as new ones are added.
SOLVER_REGISTRY: Dict[str, Type[AbstractEquilibriumSolver]] = {
    "gummel": GummelSolver,
    "picard": PicardEquilibriumSolver,       # fully periodic cells (no electrodes)
    "periodic_nk": PeriodicNKSolver,         # log-domain NK for crystalline regime
    # "newton_krylov": NewtonKrylovSolver,   # electrode systems (Dirichlet BCs)
    # "variational":   VariationalSolver,    # future
}


def make_solver(
    name: str,
    grid: Grid,
    species: Tuple[Species, ...],
    config: Optional[SolverConfig] = None,
    fmt_variant: FMTVariant = FMTVariant.WHITE_BEAR,
    **kwargs: Any,
) -> AbstractEquilibriumSolver:
    """
    Instantiate a solver by name.

    Args:
        name:        One of the keys in SOLVER_REGISTRY (e.g. "gummel").
        grid:        Computational grid.
        species:     Tuple of ion species.
        config:      Shared solver configuration.
        fmt_variant: FMT variant (Rosenfeld / White Bear).
        **kwargs:    Solver-specific keyword arguments forwarded to __init__.

    Returns:
        Configured solver instance.

    Example:
        solver = make_solver("gummel", grid, species,
                             well_depths={("Li+", "I0"): 0.21},
                             potential_bc={"y_low": 0.0, "y_high": V})
    """
    if name not in SOLVER_REGISTRY:
        available = list(SOLVER_REGISTRY.keys())
        raise ValueError(
            f"Unknown solver '{name}'. Available: {available}"
        )

    cls = SOLVER_REGISTRY[name]
    return cls(
        grid=grid,
        species=species,
        config=config,
        fmt_variant=fmt_variant,
        **kwargs,
    )
