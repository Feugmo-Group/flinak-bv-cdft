"""
Physical constants and unit conversions for PNP-cDFT calculations.
All values in SI units unless otherwise specified.
"""

import jax.numpy as jnp

# Fundamental constants
BOLTZMANN_CONSTANT = 1.380649e-23  # J/K
ELEMENTARY_CHARGE = 1.602176634e-19  # C
AVOGADRO_NUMBER = 6.02214076e23  # 1/mol
VACUUM_PERMITTIVITY = 8.8541878128e-12  # F/m
PLANCK_CONSTANT = 6.62607015e-34  # J·s

# Derived constants
KB_EV = 8.617333262e-5  # eV/K (Boltzmann constant in eV)
E_CHARGE_CGS = 4.80320425e-10  # esu (elementary charge in CGS)

# Unit conversions
NM_TO_M = 1e-9
M_TO_NM = 1e9
EV_TO_J = 1.602176634e-19
J_TO_EV = 1.0 / EV_TO_J
CM2_TO_M2 = 1e-4
M2_TO_CM2 = 1e4
S_PER_CM_TO_S_PER_M = 100.0


def bjerrum_length(temperature: float, dielectric: float) -> float:
    """
    Calculate Bjerrum length: l_B = e^2 / (4π ε₀ ε k_B T)
    
    Args:
        temperature: Temperature in Kelvin
        dielectric: Relative dielectric constant
        
    Returns:
        Bjerrum length in nanometers
    """
    l_B_m = (ELEMENTARY_CHARGE**2) / (
        4.0 * jnp.pi * VACUUM_PERMITTIVITY * dielectric * BOLTZMANN_CONSTANT * temperature
    )
    return l_B_m * M_TO_NM


def debye_length(
    temperature: float,
    dielectric: float,
    ionic_strength: float,
) -> float:
    """
    Calculate Debye screening length: λ_D = √(ε₀ ε k_B T / (2 e² I))
    
    Args:
        temperature: Temperature in Kelvin
        dielectric: Relative dielectric constant
        ionic_strength: Ionic strength in 1/nm³
        
    Returns:
        Debye length in nanometers
    """
    # Convert ionic strength to SI (1/m³)
    I_si = ionic_strength * (M_TO_NM**3)
    
    lambda_D_m = jnp.sqrt(
        VACUUM_PERMITTIVITY * dielectric * BOLTZMANN_CONSTANT * temperature
        / (2.0 * ELEMENTARY_CHARGE**2 * I_si)
    )
    return lambda_D_m * M_TO_NM


def thermal_wavelength(temperature: float, mass_amu: float) -> float:
    """
    Calculate thermal de Broglie wavelength: Λ = h / √(2π m k_B T)
    
    Args:
        temperature: Temperature in Kelvin
        mass_amu: Particle mass in atomic mass units
        
    Returns:
        Thermal wavelength in nanometers
    """
    mass_kg = mass_amu * 1.66053906660e-27  # kg
    lambda_th = PLANCK_CONSTANT / jnp.sqrt(
        2.0 * jnp.pi * mass_kg * BOLTZMANN_CONSTANT * temperature
    )
    return lambda_th * M_TO_NM


def thermal_energy(temperature: float) -> float:
    """
    Calculate thermal energy k_B T in eV.
    
    Args:
        temperature: Temperature in Kelvin
        
    Returns:
        Thermal energy in eV
    """
    return KB_EV * temperature


def beta(temperature: float) -> float:
    """
    Calculate thermodynamic beta = 1/(k_B T) in 1/eV.
    
    Args:
        temperature: Temperature in Kelvin
        
    Returns:
        Beta in 1/eV
    """
    return 1.0 / (KB_EV * temperature)
