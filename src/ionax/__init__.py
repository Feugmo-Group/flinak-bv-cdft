"""
PNP-cDFT: JAX-based Poisson-Nernst-Planck with Classical Density Functional Theory

Two simulation tracks:
- cDFT (equilibrium): GummelSolver — steady-state PNP-cDFT, validated vs. Meng 2014
- DDFT (dynamic): DDFTSimulator — time-dependent, validated vs. Lian 2016 (Phase 2)
"""

from ionax.core.state import Grid, Species, SystemState, SimulationResult
from ionax.core.constants import (
    BOLTZMANN_CONSTANT,
    ELEMENTARY_CHARGE,
    bjerrum_length,
    debye_length,
)
from ionax.solvers.gummel import GummelSolver
from ionax.solvers.base import SolverConfig
from ionax.solvers.registry import make_solver
from ionax.cdft.functional import TotalExcessFreeEnergy
from ionax.cdft.fmt import FundamentalMeasureTheory, FMTVariant
from ionax.cdft.electrostatics import (
    MeanSphericalApproximation,
    ShortRangeInteractions,
)

__version__ = "0.2.0"
__all__ = [
    "Grid",
    "Species",
    "SystemState",
    "SimulationResult",
    "GummelSolver",
    "SolverConfig",
    "make_solver",
    "TotalExcessFreeEnergy",
    "FundamentalMeasureTheory",
    "FMTVariant",
    "MeanSphericalApproximation",
    "ShortRangeInteractions",
    "BOLTZMANN_CONSTANT",
    "ELEMENTARY_CHARGE",
    "bjerrum_length",
    "debye_length",
]
