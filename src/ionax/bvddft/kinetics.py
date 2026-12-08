"""Electrode rate laws for the reacting cation M^{n+} (M <-> M^{n+} + n e-).

All laws are linear in the coarse-grained reaction-zone density rho_CG:

    f^R = k_a * rho0 - k_c * rho_CG      [nm^-3 s^-1]

with f^R > 0 meaning production of cations (anodic dissolution). The
reaction acts uniformly over the zone sigma/2 <= z <= sigma/2 + Delta, so the
areal flux is J = f^R * Delta and the current i = n e J (anodic positive).
This covers
  * Liu (2020) first-order kinetics,  f^R = k (rho0 - rho_CG);
  * Chen et al. (2022) Butler-Volmer kinetics. Their Eq. for the consumption
    rate, k0 e^{-alpha n eta/VT} (rho - rho0 e^{n eta/VT}), becomes
    k_a = k0 e^{(1-alpha) n eta/VT}, k_c = k0 e^{-alpha n eta/VT}. Unlike the
    NumPy tutorial, the sign of the current is kept.
"""

import equinox as eqx
import jax.numpy as jnp


class FirstOrder(eqx.Module):
    """Liu (2020): f^R = k (rho0 - rho_CG). The potential enters only via psi."""

    k: jnp.ndarray       # s^-1
    rho0: jnp.ndarray    # nm^-3

    def rates(self, eta, VT):
        return self.k, self.k


class ButlerVolmer(eqx.Module):
    """Chen et al. (2022): k_a = k0 e^{(1-alpha) n eta/VT}, k_c = k0 e^{-alpha n eta/VT}."""

    k0: jnp.ndarray      # s^-1
    alpha: jnp.ndarray   # cathodic transfer coefficient (1 - alpha is anodic)
    n: jnp.ndarray       # electrons transferred
    rho0: jnp.ndarray    # nm^-3, reference density at eta = 0

    def rates(self, eta, VT):
        x = self.n * eta / VT
        return self.k0 * jnp.exp((1.0 - self.alpha) * x), self.k0 * jnp.exp(-self.alpha * x)
