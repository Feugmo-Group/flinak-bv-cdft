"""Butler-Volmer time-dependent classical DFT (BV-DDFT) in JAX.

Plan and progress: docs/BVDDFT_PLAN.md. Units: see ``units``.
"""

import jax

jax.config.update("jax_enable_x64", True)

from ionax.bvddft import units  # noqa: E402
from ionax.bvddft.grid1d import Grid1D, composite_grid, geometric_grid, uniform_grid  # noqa: E402
from ionax.bvddft.params import Electrolyte  # noqa: E402

__all__ = ["units", "Grid1D", "composite_grid", "geometric_grid", "uniform_grid", "Electrolyte"]
