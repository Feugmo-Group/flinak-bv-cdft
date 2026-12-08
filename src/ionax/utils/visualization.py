"""
Visualization utilities for PNP-cDFT simulations.

Provides functions for plotting:
- Density profiles
- Potential distributions
- Conductivity vs temperature/size
- Flux vectors
- 2D cross-sections
"""

from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path

import jax.numpy as jnp
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.figure import Figure
from matplotlib.axes import Axes
import numpy as np
from jaxtyping import Array, Float

from ionax.core.state import SystemState, SimulationResult, Grid


def setup_style():
    """Set up publication-quality matplotlib style."""
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams.update({
        'font.size': 12,
        'axes.labelsize': 14,
        'axes.titlesize': 14,
        'legend.fontsize': 11,
        'xtick.labelsize': 11,
        'ytick.labelsize': 11,
        'figure.figsize': (8, 6),
        'figure.dpi': 100,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
    })


def plot_density_profile_1d(
    state: SystemState,
    species_names: Optional[List[str]] = None,
    direction: int = 1,  # 0=x, 1=y, 2=z
    slice_indices: Optional[Tuple[int, int]] = None,
    ax: Optional[Axes] = None,
    **kwargs,
) -> Tuple[Figure, Axes]:
    """
    Plot 1D density profiles along specified direction.
    
    Args:
        state: SystemState with density data
        species_names: List of species to plot (all if None)
        direction: 0=x, 1=y, 2=z
        slice_indices: Indices for orthogonal dimensions
        ax: Existing axes (creates new if None)
        
    Returns:
        Figure and Axes objects
    """
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()
    
    grid = state.grid
    coords = [grid.x, grid.y, grid.z][direction]
    labels = ['x', 'y', 'z']
    
    if species_names is None:
        species_names = [sp.name for sp in state.species]
    
    if slice_indices is None:
        # Use middle indices
        other_dims = [i for i in range(3) if i != direction]
        slice_indices = (
            [grid.nx, grid.ny, grid.nz][other_dims[0]] // 2,
            [grid.nx, grid.ny, grid.nz][other_dims[1]] // 2,
        )
    
    for sp_name in species_names:
        rho = state.densities[sp_name]
        
        # Extract 1D profile
        if direction == 0:
            profile = rho[:, slice_indices[0], slice_indices[1]]
        elif direction == 1:
            profile = rho[slice_indices[0], :, slice_indices[1]]
        else:
            profile = rho[slice_indices[0], slice_indices[1], :]
        
        ax.plot(coords, np.array(profile), label=sp_name, **kwargs)
    
    ax.set_xlabel(f'{labels[direction]} (nm)')
    ax.set_ylabel(r'Density (nm$^{-3}$)')
    ax.legend()
    ax.set_title('Density Profile')
    
    return fig, ax


def plot_density_2d(
    state: SystemState,
    species_name: str,
    plane: str = 'xy',  # 'xy', 'xz', or 'yz'
    slice_index: Optional[int] = None,
    ax: Optional[Axes] = None,
    cmap: str = 'viridis',
    **kwargs,
) -> Tuple[Figure, Axes]:
    """
    Plot 2D density cross-section.
    """
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()
    
    grid = state.grid
    rho = state.densities[species_name]
    
    if slice_index is None:
        slice_index = {'xy': grid.nz // 2, 'xz': grid.ny // 2, 'yz': grid.nx // 2}[plane]
    
    if plane == 'xy':
        data = rho[:, :, slice_index].T
        extent = [0, grid.lx, 0, grid.ly]
        xlabel, ylabel = 'x (nm)', 'y (nm)'
    elif plane == 'xz':
        data = rho[:, slice_index, :].T
        extent = [0, grid.lx, 0, grid.lz]
        xlabel, ylabel = 'x (nm)', 'z (nm)'
    else:  # yz
        data = rho[slice_index, :, :].T
        extent = [0, grid.ly, 0, grid.lz]
        xlabel, ylabel = 'y (nm)', 'z (nm)'
    
    im = ax.imshow(
        np.array(data), origin='lower', extent=extent,
        aspect='auto', cmap=cmap, **kwargs
    )
    plt.colorbar(im, ax=ax, label=r'Density (nm$^{-3}$)')
    
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(f'{species_name} Density ({plane} plane)')
    
    return fig, ax


def plot_potential_2d(
    state: SystemState,
    plane: str = 'xy',
    slice_index: Optional[int] = None,
    ax: Optional[Axes] = None,
    cmap: str = 'RdBu_r',
    **kwargs,
) -> Tuple[Figure, Axes]:
    """
    Plot 2D electrostatic potential cross-section.
    """
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()
    
    grid = state.grid
    phi = state.potential
    
    if slice_index is None:
        slice_index = {'xy': grid.nz // 2, 'xz': grid.ny // 2, 'yz': grid.nx // 2}[plane]
    
    if plane == 'xy':
        data = phi[:, :, slice_index].T
        extent = [0, grid.lx, 0, grid.ly]
        xlabel, ylabel = 'x (nm)', 'y (nm)'
    elif plane == 'xz':
        data = phi[:, slice_index, :].T
        extent = [0, grid.lx, 0, grid.lz]
        xlabel, ylabel = 'x (nm)', 'z (nm)'
    else:
        data = phi[slice_index, :, :].T
        extent = [0, grid.ly, 0, grid.lz]
        xlabel, ylabel = 'y (nm)', 'z (nm)'
    
    # Symmetric colormap around zero
    vmax = max(abs(np.array(data).min()), abs(np.array(data).max()))
    
    im = ax.imshow(
        np.array(data), origin='lower', extent=extent,
        aspect='auto', cmap=cmap, vmin=-vmax, vmax=vmax, **kwargs
    )
    plt.colorbar(im, ax=ax, label='Potential (kT/e)')
    
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(f'Electrostatic Potential ({plane} plane)')
    
    return fig, ax


def plot_conductivity_vs_temperature(
    temperatures: Float[Array, "n"],
    conductivities: Float[Array, "n"],
    species_name: str = "Li+",
    ax: Optional[Axes] = None,
    **kwargs,
) -> Tuple[Figure, Axes]:
    """
    Plot conductivity vs temperature.
    """
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()
    
    ax.plot(np.array(temperatures), np.array(conductivities) * 1e7, 'o-', **kwargs)
    ax.set_xlabel('Temperature (K)')
    ax.set_ylabel(r'Conductivity ($\times 10^{-7}$ S/cm)')
    ax.set_title(f'{species_name} Conductivity vs Temperature')
    
    return fig, ax


def plot_conductivity_vs_size(
    sizes: Float[Array, "n"],
    conductivities: Float[Array, "n"],
    species_name: str = "Li+",
    ax: Optional[Axes] = None,
    **kwargs,
) -> Tuple[Figure, Axes]:
    """
    Plot conductivity vs particle size.
    """
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()
    
    ax.plot(np.array(sizes), np.array(conductivities) * 1e7, 'o-', **kwargs)
    ax.set_xlabel('Particle size (nm)')
    ax.set_ylabel(r'Conductivity ($\times 10^{-7}$ S/cm)')
    ax.set_title(f'{species_name} Conductivity vs Size')
    
    return fig, ax


def plot_convergence_history(
    history: Dict[str, Array],
    ax: Optional[Axes] = None,
    **kwargs,
) -> Tuple[Figure, Axes]:
    """
    Plot convergence history from simulation.
    """
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()
    
    iterations = np.array(history['iteration'])
    
    if 'error_potential' in history:
        ax.semilogy(iterations, np.array(history['error_potential']), 
                   label='Potential error', **kwargs)
    if 'error_density' in history:
        ax.semilogy(iterations, np.array(history['error_density']), 
                   label='Density error', **kwargs)
    
    ax.set_xlabel('Iteration')
    ax.set_ylabel('Relative Error')
    ax.set_title('Convergence History')
    ax.legend()
    
    return fig, ax


def plot_free_energy_components(
    state: SystemState,
    ax: Optional[Axes] = None,
) -> Tuple[Figure, Axes]:
    """
    Plot free energy component contributions.
    """
    if ax is None:
        fig, ax = plt.subplots()
    else:
        fig = ax.get_figure()
    
    components = ['hard_sphere', 'coulomb', 'electrostatic_corr', 'short_range']
    
    for sp in state.species:
        values = [
            float(jnp.mean(state.chemical_potentials[sp.name].get(comp, jnp.zeros(1))))
            for comp in components
        ]
        ax.bar(components, values, alpha=0.7, label=sp.name)
    
    ax.set_ylabel('Chemical Potential (kT)')
    ax.set_title('Free Energy Components')
    ax.legend()
    plt.xticks(rotation=45)
    
    return fig, ax


def create_summary_figure(
    result: SimulationResult,
    save_path: Optional[Union[str, Path]] = None,
) -> Figure:
    """
    Create a comprehensive summary figure with multiple panels.
    """
    setup_style()
    
    fig = plt.figure(figsize=(15, 10))
    
    state = result.final_state
    
    # Panel 1: Density profiles (1D)
    ax1 = fig.add_subplot(2, 3, 1)
    plot_density_profile_1d(state, direction=1, ax=ax1)
    
    # Panel 2: Potential profile (1D)
    ax2 = fig.add_subplot(2, 3, 2)
    grid = state.grid
    phi_1d = state.potential[grid.nx//2, :, grid.nz//2]
    ax2.plot(grid.y, np.array(phi_1d))
    ax2.set_xlabel('y (nm)')
    ax2.set_ylabel('Potential (kT/e)')
    ax2.set_title('Potential Profile')
    
    # Panel 3: Density 2D (first species)
    ax3 = fig.add_subplot(2, 3, 3)
    first_species = state.species[0].name
    plot_density_2d(state, first_species, plane='xy', ax=ax3)
    
    # Panel 4: Potential 2D
    ax4 = fig.add_subplot(2, 3, 4)
    plot_potential_2d(state, plane='xy', ax=ax4)
    
    # Panel 5: Convergence history (if available)
    ax5 = fig.add_subplot(2, 3, 5)
    if result.history is not None:
        plot_convergence_history(result.history, ax=ax5)
    else:
        ax5.text(0.5, 0.5, 'No history saved', ha='center', va='center',
                transform=ax5.transAxes)
        ax5.set_title('Convergence History')
    
    # Panel 6: Summary text
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.axis('off')
    
    summary_text = f"""Simulation Summary
    
Temperature: {state.temperature:.1f} K
Dielectric: {state.dielectric:.1f}
Grid: {grid.nx}×{grid.ny}×{grid.nz}
Domain: {grid.lx:.2f}×{grid.ly:.2f}×{grid.lz:.2f} nm³
Converged: {state.converged}
Iterations: {state.iteration}
"""
    ax6.text(0.1, 0.9, summary_text, transform=ax6.transAxes, 
            verticalalignment='top', fontfamily='monospace', fontsize=11)
    
    plt.tight_layout()
    
    if save_path is not None:
        plt.savefig(save_path)
        print(f"Saved figure to {save_path}")
    
    return fig


def save_all_figures(
    result: SimulationResult,
    output_dir: Union[str, Path],
    format: str = 'png',
    dpi: int = 300,
):
    """
    Save all standard visualization figures.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    state = result.final_state
    
    # Summary figure
    fig = create_summary_figure(result)
    fig.savefig(output_dir / f'summary.{format}', dpi=dpi)
    plt.close(fig)
    
    # Individual density profiles for each species
    for sp in state.species:
        fig, ax = plt.subplots()
        plot_density_profile_1d(state, [sp.name], direction=1, ax=ax)
        fig.savefig(output_dir / f'density_{sp.name}.{format}', dpi=dpi)
        plt.close(fig)
        
        # 2D plots
        fig, ax = plt.subplots()
        plot_density_2d(state, sp.name, plane='xy', ax=ax)
        fig.savefig(output_dir / f'density_2d_{sp.name}.{format}', dpi=dpi)
        plt.close(fig)
    
    # Potential
    fig, ax = plt.subplots()
    plot_potential_2d(state, plane='xy', ax=ax)
    fig.savefig(output_dir / f'potential_2d.{format}', dpi=dpi)
    plt.close(fig)
    
    print(f"Saved all figures to {output_dir}")
