"""
MLIP-derived external-potential pipeline (Project Plan Phase 1).

Turns machine-learned-interatomic-potential (MLIP) molecular dynamics
trajectories into inputs for the continuum PNP-cDFT solvers:

    MD trajectory ──▶ ρ_Li(r) one-body density        (density.py)
                 ──▶ V_ext(r) = −kT ln(ρ/ρ_ref)       (boltzmann.py)
                 ──▶ D(r) local diffusivity            (diffusivity.py)
                 ──▶ per-species external potential    (adapter.py)
                      consumed by GummelSolver(external_potentials=...)

Validation helpers (barrier extraction, MD/continuum D(T) overlap) live in
validate.py.

All array code is JAX-first (JIT/grad compatible, GPU-ready); trajectory
file I/O is plain Python streaming so large trajectories never have to fit
in memory.
"""

from ionax.landscape.density import (
    Frame,
    accumulate_density,
    density_from_frames,
    gaussian_smooth_fft,
    iter_extxyz,
    iter_lammpstrj,
)
from ionax.landscape.boltzmann import boltzmann_invert, resample_to_grid
from ionax.landscape.diffusivity import (
    constant_diffusivity,
    effective_diffusivity_1d,
    local_diffusivity_msd,
)
from ionax.landscape.validate import landscape_barriers, overlap_check
from ionax.landscape.adapter import to_external_potential

__all__ = [
    "Frame",
    "accumulate_density",
    "density_from_frames",
    "gaussian_smooth_fft",
    "iter_extxyz",
    "iter_lammpstrj",
    "boltzmann_invert",
    "resample_to_grid",
    "constant_diffusivity",
    "effective_diffusivity_1d",
    "local_diffusivity_msd",
    "landscape_barriers",
    "overlap_check",
    "to_external_potential",
]
