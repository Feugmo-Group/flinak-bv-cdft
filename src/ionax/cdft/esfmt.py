"""
esFMT (Explicitly Stable FMT) — Lutsko 2020 parameterization.

Φ₃ = [A(n₂³ − 3n₂|nv₂|² + 3nv₂·T·nv₂ − Tr(T³))
     + B(n₂³ − 3n₂Tr(T²) + 2Tr(T³))] / (24π(1−η)²)

A, B can be scalar floats OR JAX arrays (spatially varying fields).
C = 8A + 2B − 9 controls EOS deviation from Percus-Yevick.

Special values
--------------
A=1.5, B=−1.5 → Tarazona (PY line, C=0)
A=1,   B=−1   → White Bear / Carnahan-Starling (C=−3, default)
A=1,   B=0    → Lutsko original (C=−1)

Reference: J.F. Lutsko, Phys. Rev. E 102, 062137 (2020).
Ported from: fluidax/functionals/esfmt.py
"""

from dataclasses import dataclass
from typing import Optional, Union

import equinox as eqx
import jax.numpy as jnp
from jaxtyping import Array


@dataclass
class WeightedDensities:
    """Container for all scalar + tensor FMT weighted-density fields."""
    n0: Array
    n1: Array
    n2: Array
    eta: Array          # = n3 (packing fraction)
    nv1_dot_nv2: Array  # nv1 · nv2 (vector contraction)
    nv2_sq: Array       # |nv2|² (vector magnitude squared)
    nvTnv: Array        # nv2 · T · nv2  (tensor contraction)
    T2: Array           # Tr(T²)
    T3: Array           # Tr(T³)


class esFMTFunctional(eqx.Module):
    """Lutsko esFMT with (A, B) parameters and optional Warp GPU dispatch.

    Parameters
    ----------
    A, B : float
        esFMT parameters.  Default A=1, B=−1 → Carnahan-Starling EOS.
    use_warp : bool
        If True, route Φ through a fused Warp kernel when ``warp-lang`` is
        installed and a CUDA device is present.  The Warp kernel carries
        ``enable_backward=True`` so ``jax.grad`` works through it on GPU.
        Falls back to pure-JAX automatically when Warp/CUDA is unavailable.
    """

    A_default: float
    B_default: float
    use_warp: bool = eqx.field(static=True)

    def __init__(self, A: float = 1.0, B: float = -1.0, use_warp: bool = False):
        self.A_default = float(A)
        self.B_default = float(B)
        self.use_warp = use_warp

    def free_energy_density(
        self,
        n: WeightedDensities,
        A: Optional[Union[float, Array]] = None,
        B: Optional[Union[float, Array]] = None,
    ) -> Array:
        """Compute esFMT free energy density Φ(r).

        Parameters
        ----------
        n : WeightedDensities
        A, B : float or Array, optional
            Override instance defaults (useful for spatially varying fields).

        Returns
        -------
        Array
            Φ(r), same shape as n.n0.
        """
        A = self.A_default if A is None else A
        B = self.B_default if B is None else B

        if self.use_warp:
            from ionax.warp_backend import WARP_AVAILABLE, fused_phi_esfmt

            if WARP_AVAILABLE:
                A_field = jnp.broadcast_to(jnp.asarray(A, dtype=jnp.float32), n.n0.shape)
                B_field = jnp.broadcast_to(jnp.asarray(B, dtype=jnp.float32), n.n0.shape)
                return fused_phi_esfmt(
                    n.n0, n.n1, n.n2, n.eta,
                    n.nv1_dot_nv2, n.nv2_sq,
                    n.nvTnv, n.T2, n.T3,
                    A_field, B_field,
                )
            # Fall through to JAX path when warp-lang missing.

        eta = jnp.clip(n.eta, 1e-12, 1 - 1e-8)
        one_m_eta = 1.0 - eta

        Phi1 = -n.n0 * jnp.log(one_m_eta)
        Phi2 = (n.n1 * n.n2 - n.nv1_dot_nv2) / one_m_eta

        term_A = n.n2**3 - 3 * n.n2 * n.nv2_sq + 3 * n.nvTnv - n.T3
        term_B = n.n2**3 - 3 * n.n2 * n.T2 + 2 * n.T3
        Phi3 = (A * term_A + B * term_B) / (24.0 * jnp.pi * one_m_eta**2)

        return jnp.where(n.eta >= 0.999, 1e10, Phi1 + Phi2 + Phi3)

    # ── Bulk thermodynamics (Lutsko/Carnahan-Starling) ─────────────────────

    def bulk_Z(self, eta: Array, A=None, B=None) -> Array:
        """Compressibility factor Z = p/(ρkT) — Lutsko esFMT."""
        A = self.A_default if A is None else A
        B = self.B_default if B is None else B
        C = 8 * A + 2 * B - 9
        # Z_PY + C·η²/[3(1−η)³]
        Z_PY = (1 + eta + eta**2) / (1 - eta)**3
        return Z_PY + eta**2 / (3 * (1 - eta)**3) * C

    def bulk_mu_ex(self, eta: Array, A=None, B=None) -> Array:
        """Excess chemical potential βμ_ex — Lutsko esFMT."""
        A = self.A_default if A is None else A
        B = self.B_default if B is None else B
        C = 8 * A + 2 * B - 9
        # μ_ex^RF + C·η²(3−η)/[6(1−η)³]
        mu_RF = -jnp.log(1 - eta) + eta * (14 - 13 * eta + 5 * eta**2) / (2 * (1 - eta)**3)
        return mu_RF + (eta**2 * (3 - eta) / (6 * (1 - eta)**3)) * C

    @property
    def C(self) -> float:
        return 8 * self.A_default + 2 * self.B_default - 9

    def __repr__(self) -> str:
        return f"esFMTFunctional(A={self.A_default}, B={self.B_default}, C={self.C:.2f})"
