"""
State containers for PNP-cDFT simulations using Equinox.
"""

from typing import Optional, Dict, Any, Tuple
from functools import partial

import jax
import jax.numpy as jnp
import equinox as eqx
from jaxtyping import Array, Float


class Grid(eqx.Module):
    """
    3D computational grid specification.
    
    Attributes:
        nx, ny, nz: Number of grid points in each direction
        lx, ly, lz: Domain lengths in nanometers
        dx, dy, dz: Grid spacings in nanometers
        x, y, z: 1D coordinate arrays
        X, Y, Z: 3D meshgrid arrays (computed on demand)
    """
    nx: int = eqx.field(static=True)
    ny: int = eqx.field(static=True)
    nz: int = eqx.field(static=True)
    lx: float
    ly: float
    lz: float
    dx: float
    dy: float
    dz: float
    x: Float[Array, "nx"]
    y: Float[Array, "ny"]
    z: Float[Array, "nz"]
    
    def __init__(
        self,
        nx: int,
        ny: int,
        nz: int,
        lx: float,
        ly: float,
        lz: float,
    ):
        self.nx = nx
        self.ny = ny
        self.nz = nz
        self.lx = lx
        self.ly = ly
        self.lz = lz
        self.dx = lx / nx
        self.dy = ly / ny
        self.dz = lz / nz
        self.x = jnp.linspace(0, lx, nx, endpoint=False) + self.dx / 2
        self.y = jnp.linspace(0, ly, ny, endpoint=False) + self.dy / 2
        self.z = jnp.linspace(0, lz, nz, endpoint=False) + self.dz / 2
    
    @property
    def shape(self) -> Tuple[int, int, int]:
        return (self.nx, self.ny, self.nz)
    
    @property
    def n_points(self) -> int:
        return self.nx * self.ny * self.nz
    
    @property
    def volume_element(self) -> float:
        return self.dx * self.dy * self.dz
    
    def meshgrid(self) -> Tuple[Array, Array, Array]:
        """Generate 3D meshgrid arrays."""
        return jnp.meshgrid(self.x, self.y, self.z, indexing='ij')
    
    @property
    def k_vectors(self) -> Tuple[Array, Array, Array]:
        """Generate FFT frequency vectors."""
        kx = 2 * jnp.pi * jnp.fft.fftfreq(self.nx, self.dx)
        ky = 2 * jnp.pi * jnp.fft.fftfreq(self.ny, self.dy)
        kz = 2 * jnp.pi * jnp.fft.fftfreq(self.nz, self.dz)
        return kx, ky, kz


class Species(eqx.Module):
    """
    Ion species specification.
    
    Attributes:
        name: Species identifier
        valence: Charge number (with sign)
        diameter: Hard-sphere diameter in nm
        diffusion_coeff: Diffusion coefficient in cm²/s
        mass: Atomic mass in amu
        bulk_density: Bulk number density in 1/nm³
    """
    name: str = eqx.field(static=True)
    valence: int
    diameter: float
    diffusion_coeff: float
    mass: float
    bulk_density: float
    
    @property
    def radius(self) -> float:
        return self.diameter / 2.0


class SystemState(eqx.Module):
    """
    Complete state of the PNP-cDFT system.
    
    Attributes:
        grid: Computational grid
        species: List of ion species
        densities: Dict mapping species name to density field
        potential: Electrostatic potential field
        chemical_potentials: Dict of chemical potential components
        temperature: System temperature in Kelvin
        dielectric: Relative dielectric constant
        iteration: Current iteration number
        converged: Convergence flag
    """
    grid: Grid
    species: Tuple[Species, ...]
    densities: Dict[str, Float[Array, "nx ny nz"]]
    potential: Float[Array, "nx ny nz"]
    chemical_potentials: Dict[str, Dict[str, Float[Array, "nx ny nz"]]]
    temperature: float
    dielectric: float
    iteration: int
    converged: bool
    
    @classmethod
    def initialize(
        cls,
        grid: Grid,
        species: Tuple[Species, ...],
        temperature: float,
        dielectric: float,
        initial_densities: Optional[Dict[str, Array]] = None,
        initial_potential: Optional[Array] = None,
    ) -> "SystemState":
        """
        Initialize system state with uniform densities and zero potential.
        """
        if initial_densities is None:
            densities = {
                sp.name: jnp.ones(grid.shape) * sp.bulk_density
                for sp in species
            }
        else:
            densities = initial_densities
            
        if initial_potential is None:
            potential = jnp.zeros(grid.shape)
        else:
            potential = initial_potential
            
        chemical_potentials = {
            sp.name: {
                "ideal": jnp.zeros(grid.shape),
                "hard_sphere": jnp.zeros(grid.shape),
                "coulomb": jnp.zeros(grid.shape),
                "electrostatic_corr": jnp.zeros(grid.shape),
                "short_range": jnp.zeros(grid.shape),
            }
            for sp in species
        }
        
        return cls(
            grid=grid,
            species=species,
            densities=densities,
            potential=potential,
            chemical_potentials=chemical_potentials,
            temperature=temperature,
            dielectric=dielectric,
            iteration=0,
            converged=False,
        )
    
    def get_species(self, name: str) -> Species:
        """Get species by name."""
        for sp in self.species:
            if sp.name == name:
                return sp
        raise ValueError(f"Species '{name}' not found")
    
    @property
    def total_charge_density(self) -> Float[Array, "nx ny nz"]:
        """Compute total charge density from ion densities."""
        charge = jnp.zeros(self.grid.shape)
        for sp in self.species:
            charge = charge + sp.valence * self.densities[sp.name]
        return charge
    
    @property
    def ionic_strength(self) -> Float[Array, "nx ny nz"]:
        """Compute local ionic strength: I = 0.5 * Σ ρ_i q_i²"""
        I = jnp.zeros(self.grid.shape)
        for sp in self.species:
            I = I + 0.5 * sp.valence**2 * self.densities[sp.name]
        return I
    
    def total_excess_chemical_potential(self, species_name: str) -> Float[Array, "nx ny nz"]:
        """Sum all excess chemical potential components for a species."""
        mu = self.chemical_potentials[species_name]
        return (
            mu["hard_sphere"] 
            + mu["coulomb"] 
            + mu["electrostatic_corr"] 
            + mu["short_range"]
        )


class SimulationResult(eqx.Module):
    """
    Container for simulation results and analysis.
    """
    final_state: SystemState
    history: Optional[Dict[str, Array]] = None
    conductivity: Optional[Dict[str, float]] = None
    flux: Optional[Dict[str, Float[Array, "nx ny nz 3"]]] = None
    
    def compute_conductivity(self, direction: int = 1) -> Dict[str, float]:
        """
        Nernst-Einstein approximation of ionic conductivity (S/cm).

        WARNING: This is a bulk approximation that ignores the non-uniform
        density profile in space-charge layers. It will overestimate conductivity
        in systems with strong interfacial effects (e.g. LiPON near electrodes).

        For the accurate flux-integral conductivity (Meng 2014 Eq. 6), use:
            solver.compute_conductivity(state, applied_voltage)
        where `solver` is a GummelSolver (inherits from AbstractEquilibriumSolver).
        The converged SimulationResult.conductivity field is also set by GummelSolver.solve().
        """
        from ionax.core.constants import ELEMENTARY_CHARGE, BOLTZMANN_CONSTANT

        state = self.final_state
        kT = BOLTZMANN_CONSTANT * state.temperature

        conductivities = {}
        for sp in state.species:
            D = sp.diffusion_coeff * 1e-4          # cm²/s → m²/s
            rho_avg = jnp.mean(state.densities[sp.name]) * 1e27  # nm⁻³ → m⁻³
            sigma = D * rho_avg * sp.valence**2 * ELEMENTARY_CHARGE**2 / kT
            conductivities[sp.name] = float(sigma * 0.01)  # S/m → S/cm

        return conductivities
