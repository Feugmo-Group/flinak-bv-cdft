"""
Adapter: landscape V_ext → the per-species external-potential dict consumed
by the equilibrium solvers.

How the hook works
------------------
In ``GummelSolver.solve_step`` the electrochemical driving potential is
V = z·φ + μ_ex (kT units), where μ_ex comes from the cDFT functional
(FMT + MSA + square-well short-range).  ``GummelSolver`` accepts a
keyword-optional ``external_potentials={species_name: V_ext_kT}`` that is
added directly into μ_ex — exactly where the square-well "lattice
attraction" (``well_depths`` + ``lattice_densities``, Meng 2014) enters.
An MLIP-derived landscape therefore REPLACES the square-well model cleanly:
pass ``external_potentials=to_external_potential(...)`` and omit
``well_depths``/``lattice_densities``.
"""

from typing import Dict, Mapping, Optional, Sequence, Union

import jax.numpy as jnp
from jaxtyping import Array, Float

from ionax.core.constants import KB_EV
from ionax.core.state import Species


def to_external_potential(
    V_ext: Union[
        Float[Array, "nx ny nz"],
        Mapping[str, Float[Array, "nx ny nz"]],
    ],
    species: Sequence[Union[Species, str]],
    unit: str = "kT",
    temperature: Optional[float] = None,
) -> Dict[str, Float[Array, "nx ny nz"]]:
    """Package a landscape potential for ``GummelSolver(external_potentials=…)``.

    Args:
        V_ext: Either a single 3D array (applied to every listed species —
            the usual single-mobile-ion case) or a mapping
            {species_name: array} for per-species landscapes.  Must already
            be resampled onto the solver Grid
            (``ionax.landscape.boltzmann.resample_to_grid``).
        species: Species objects or names the potential applies to.
        unit: "kT" (already reduced; passed through) or "eV" (converted
            using ``temperature`` — the solver's internal μ_ex convention is
            dimensionless kT units, matching the Slotboom transform).
        temperature: Required when unit="eV".

    Returns:
        Dict {species_name: V_ext in kT units} — the exact structure the
        solver adds into μ_ex.

    Example:
        >>> rho, cell, _ = density_from_frames(iter_extxyz("md.extxyz"), (64, 64, 64))
        >>> V_eV = boltzmann_invert(rho, rho.mean(), temperature=600.0)
        >>> V_grid = resample_to_grid(V_eV, cell, grid, source_unit_to_nm=0.1)
        >>> ext = to_external_potential(V_grid, [li], unit="eV", temperature=300.0)
        >>> solver = GummelSolver(grid, (li,), external_potentials=ext)
    """
    if unit not in ("kT", "eV"):
        raise ValueError(f"unit must be 'kT' or 'eV', got {unit!r}")
    if unit == "eV":
        if temperature is None:
            raise ValueError("temperature is required when unit='eV'")
        scale = 1.0 / (KB_EV * temperature)
    else:
        scale = 1.0

    names = [sp.name if isinstance(sp, Species) else sp for sp in species]

    if isinstance(V_ext, Mapping):
        unknown = set(V_ext) - set(names)
        if unknown:
            raise ValueError(
                f"V_ext has entries for unknown species: {sorted(unknown)}"
            )
        return {name: jnp.asarray(v) * scale for name, v in V_ext.items()}

    V = jnp.asarray(V_ext) * scale
    return {name: V for name in names}
