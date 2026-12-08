"""Equilibrium PNP-cDFT solvers."""

from ionax.solvers.base import AbstractEquilibriumSolver, SolverConfig
from ionax.solvers.gummel import GummelSolver
from ionax.solvers.newton_krylov import NewtonKrylovSolver
from ionax.solvers.anderson import AndersonGummelSolver
from ionax.solvers.picard import PicardEquilibriumSolver, PeriodicNKSolver
from ionax.solvers.registry import SOLVER_REGISTRY, make_solver

__all__ = [
    "AbstractEquilibriumSolver",
    "SolverConfig",
    "GummelSolver",
    "NewtonKrylovSolver",
    "AndersonGummelSolver",
    "PicardEquilibriumSolver",
    "PeriodicNKSolver",
    "SOLVER_REGISTRY",
    "make_solver",
]
