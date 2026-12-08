"""Units for the BV-DDFT track.

Internal units: lengths in nm, densities in nm^-3, time in s, diffusion
coefficients in nm^2/s, energies in k_B T, potentials reduced as
psi = e phi / (k_B T). Conversions to lab units live here and nowhere else.
"""

import math

from ionax.core.constants import (
    AVOGADRO_NUMBER as NA,
    BOLTZMANN_CONSTANT as KB,
    ELEMENTARY_CHARGE as QE,
    VACUUM_PERMITTIVITY as EPS0,
)

__all__ = [
    "NA", "KB", "QE", "EPS0",
    "thermal_voltage", "bjerrum_nm",
    "mol_L_to_nm3", "nm3_to_mol_L",
    "m2s_to_nm2s", "cm2s_to_nm2s",
    "flux_to_A_cm2",
]


def thermal_voltage(T):
    """k_B T / e in volts."""
    return KB * T / QE


def bjerrum_nm(eps_r, T):
    """Bjerrum length e^2 / (4 pi eps0 eps_r k_B T) in nm."""
    return QE**2 / (4.0 * math.pi * EPS0 * eps_r * KB * T) * 1e9


def mol_L_to_nm3(c):
    """mol/L -> nm^-3."""
    return c * NA * 1e3 * 1e-27


def nm3_to_mol_L(rho):
    """nm^-3 -> mol/L."""
    return rho / (NA * 1e3 * 1e-27)


def m2s_to_nm2s(D):
    return D * 1e18


def cm2s_to_nm2s(D):
    return D * 1e14


def flux_to_A_cm2(J, n_elec):
    """Areal reaction flux J [nm^-2 s^-1] carrying n_elec electrons -> A/cm^2."""
    return n_elec * QE * J * 1e14
