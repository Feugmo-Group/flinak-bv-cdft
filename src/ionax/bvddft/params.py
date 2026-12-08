"""Parameter containers for the BV-DDFT track.

Every physical number is an array leaf of an equinox Module, so a solve can be
differentiated with respect to it. Integers that fix array shapes or branch
structure (species count, reacting-species index) are static fields.
"""

import equinox as eqx
import jax.numpy as jnp
import numpy as np

from ionax.bvddft import units


class Electrolyte(eqx.Module):
    """Charged hard spheres in a continuum solvent (primitive model).

    Attributes are per species, shape (S,), in internal units: sigma [nm],
    Z [e], rho_b [nm^-3], D [nm^2/s]; T [K], eps_r and the derived Bjerrum
    length lB [nm] are scalars.
    """

    sigma: jnp.ndarray
    Z: jnp.ndarray
    rho_b: jnp.ndarray
    D: jnp.ndarray
    T: jnp.ndarray
    eps_r: jnp.ndarray
    lB: jnp.ndarray
    names: tuple = eqx.field(static=True)

    @property
    def n_species(self):
        return len(self.names)

    @property
    def VT(self):
        """Thermal voltage [V]."""
        return units.thermal_voltage(self.T)

    @classmethod
    def from_lab_units(cls, names, sigma_nm, Z, c_mol_L, D_m2s, T=298.0, eps_r=78.3):
        """Build from diameters [nm], valences, bulk concentrations [mol/L] and D [m^2/s]."""
        f = lambda x: jnp.asarray(np.asarray(x, dtype=np.float64))
        return cls(
            sigma=f(sigma_nm),
            Z=f(Z),
            rho_b=f(units.mol_L_to_nm3(np.asarray(c_mol_L, dtype=np.float64))),
            D=f(units.m2s_to_nm2s(np.asarray(D_m2s, dtype=np.float64))),
            T=f(T),
            eps_r=f(eps_r),
            lB=f(units.bjerrum_nm(eps_r, T)),
            names=tuple(names),
        )
