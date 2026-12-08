"""
Nonlocal MSA direct-correlation electrostatic functional (Phase 0.3).

Implements the quadratic charge-correlation free-energy functional of
Frischknecht, Halligan & Parks, J. Chem. Phys. 141, 054708 (2014),
Appendix Eqs. (A10)-(A12), following Oleksy & Hansen, Mol. Phys. 104,
2871 (2006), based on Blum's analytic MSA solution for charged hard
spheres (restricted case: Waisman & Lebowitz).

Physics
-------
The correlation free energy (in kT units, densities relative to bulk):

    F_corr = -(1/2) sum_ab  II dr dr'  drho_a(r) Dc_ab(|r-r'|) drho_b(r')

    mu_a^EC(r) = dF_corr/drho_a = - sum_b I dr' Dc_ab(|r-r'|) drho_b(r')

where  Dc_ab(r) = c_ab^MSA(r) + Z_a Z_b l_B / r - c_ab^HS(r)   [paper Eq. A11]

is the MSA direct correlation function of the bulk charged-hard-sphere
mixture with the *mean-field Coulomb part added back* (the Poisson equation
already accounts for it) and the *hard-sphere (PY) part subtracted*
(FMT already accounts for it).  Only the electrostatic-correlation
remainder Dc^EC survives.

For the restricted case (equal contact diameter d), the Waisman-Lebowitz
solution gives, inside contact (r < d):

    c_ab^el(r) = -Z_a Z_b l_B [ 2B/d - (B/d)^2 r ]
    c_ab^el(r) = -Z_a Z_b l_B / r                    (r > d, MSA closure)

so that

    Dc_ab^EC(r) = -Z_a Z_b l_B [ 2B/d - (B/d)^2 r - 1/r ]
                =  Z_a Z_b l_B (1 - B r/d)^2 / r       for r < d
    Dc_ab^EC(r) =  0                                   for r >= d

with
    B     = [x^2 + x - x (1+2x)^{1/2}] / x^2 = Gd/(1+Gd)
    x     = kappa d
    kappa^2 = 4 pi l_B sum_a rho_a Z_a^2     (NOT the 1/2 ionic-strength convention)
    G     = MSA screening parameter = [ (1+2x)^{1/2} - 1 ] / (2d)

Known MSA checks satisfied by this expression:
  * c^el(0) = -Z_a Z_b l_B 2G/(1+Gd)   (finite at the origin)
  * Dc^EC(d^-) = Z_a Z_b l_B (1-B)^2 / d  --  the MSA DCF has a genuine
    jump discontinuity at contact (like the PY hard-sphere DCF); it
    vanishes only in the strong-coupling limit x -> inf.
  * Ornstein-Zernike charge channel h_D(r<d) = 0 (core condition) is
    recovered numerically to discretization accuracy (see tests).

Planar (1D slab) projection
---------------------------
For rho = rho(z), the 3D convolution reduces to a 1D convolution with

    cbar_ab(z) = 2 pi I_{|z|}^{inf} r Dc_ab(r) dr
               = 2 pi Z_a Z_b l_B [ d (1 - B + B^2/3)
                                    - |z| + B z^2 / d - B^2 |z|^3 / (3 d^2) ]
                                                        for |z| <= d,  else 0.

(The integrand r*Dc = Z_a Z_b l_B (1 - Br/d)^2 is polynomial, so the
projection is done symbolically and hard-coded above.)  cbar is continuous
at |z| = d (value 0) with a kink of slope -(1-B)^2 there.

    mu_a^EC(z) = - sum_b I dz' cbar_ab(z - z') drho_b(z')
    F_corr / A = +(1/2) sum_a I dz drho_a(z) mu_a^EC(z)     [kT units]

Size asymmetry
--------------
For unequal diameters we use the pairwise-additive approximation
d_ab = (d_a + d_b)/2 with a per-pair B_ab = B(kappa d_ab), which is exact
in the restricted case and a controlled approximation to Blum's full
polydisperse solution otherwise (cf. Gillespie et al., J. Phys.: Condens.
Matter 14, 12129 (2002)).

Implementation notes
--------------------
* The module works without JAX: the plain-NumPy twins (``*_np`` functions)
  have no JAX dependency, so standalone example scripts can load this file
  directly (via importlib) in a NumPy-only environment.  The JAX/Equinox
  API (``NonlocalMSA1D``, ``make_mu_ec_1d``) is defined only when JAX is
  importable.
* Convolutions are linear (not circular): the density is padded on each
  side by the kernel half-width.  Behind a hard wall rho = 0, hence
  drho = -rho_bulk there; on a reservoir side drho = 0.  Pad densities are
  configurable per species.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import numpy as np

# --- optional JAX (NumPy twins below must work without it) -----------------
try:  # pragma: no cover - trivially exercised by import
    import jax
    import jax.numpy as jnp
    import equinox as eqx
    from jax import jit

    _HAS_JAX = True
except ImportError:  # pragma: no cover
    _HAS_JAX = False


__all__ = [
    "msa_kappa_sq",
    "msa_screening_gamma",
    "msa_B_parameter",
    "delta_c_ec_np",
    "cbar_planar_np",
    "build_planar_kernels_np",
    "mu_ec_planar_np",
    "f_corr_planar_np",
]
if _HAS_JAX:
    __all__ += ["NonlocalMSA1D", "make_mu_ec_1d"]


# ============================================================================
# Scalar bulk-MSA parameters (pure Python floats — usable as static values)
# ============================================================================

def msa_kappa_sq(
    rho_bulk: Sequence[float],
    valences: Sequence[float],
    lB: float,
) -> float:
    """kappa^2 = 4 pi l_B sum_a rho_a Z_a^2  (note: NOT (1/2) sum rho Z^2)."""
    s = sum(float(r) * float(z) ** 2 for r, z in zip(rho_bulk, valences))
    return 4.0 * math.pi * float(lB) * s


def msa_screening_gamma(kappa: float, d: float) -> float:
    """Restricted-MSA screening parameter G = [sqrt(1+2 kappa d) - 1]/(2d)."""
    x = float(kappa) * float(d)
    return (math.sqrt(1.0 + 2.0 * x) - 1.0) / (2.0 * float(d))


def msa_B_parameter(x: float) -> float:
    """
    Waisman-Lebowitz B(x) = [x^2 + x - x sqrt(1+2x)] / x^2 = Gd/(1+Gd).

    Evaluated in the cancellation-free equivalent form

        B = 2x / (1 + sqrt(1+2x))^2

    (multiply numerator and denominator of (s-1)/(s+1), s = sqrt(1+2x),
    by s+1).  Limits: B -> x/2 as x -> 0, B -> 1 as x -> inf.
    """
    x = float(x)
    s = math.sqrt(1.0 + 2.0 * x)
    return 2.0 * x / (1.0 + s) ** 2


# ============================================================================
# Analytic kernels — plain NumPy twins (no JAX dependency)
# ============================================================================

def delta_c_ec_np(
    r: np.ndarray,
    d: float,
    B: float,
    lB: float,
    Za: float = 1.0,
    Zb: float = 1.0,
) -> np.ndarray:
    """
    Electrostatic MSA direct-correlation remainder Dc_ab^EC(r).

        Dc^EC(r) = Za Zb l_B (1 - B r/d)^2 / r   for r < d
                 = 0                             for r >= d

    Equivalently -Za Zb l_B [2B/d - (B/d)^2 r - 1/r] inside contact:
    the +1/r piece is the mean-field Coulomb tail added back (Poisson
    handles it), so the kernel has compact support [0, d].
    """
    r = np.asarray(r, dtype=float)
    r_safe = np.where(r < 1.0e-12, 1.0e-12, r)
    val = Za * Zb * lB * (1.0 - B * r_safe / d) ** 2 / r_safe
    return np.where(r < d, val, 0.0)


def cbar_planar_np(
    z: np.ndarray,
    d: float,
    B: float,
    lB: float,
    Za: float = 1.0,
    Zb: float = 1.0,
) -> np.ndarray:
    """
    Planar 1D projection  cbar(z) = 2 pi I_{|z|}^{d} r Dc^EC(r) dr.

    Closed form (integrand is the polynomial (1 - Br/d)^2):

        cbar(z) = 2 pi Za Zb l_B [ d(1 - B + B^2/3)
                                   - |z| + B z^2/d - B^2 |z|^3/(3 d^2) ]
        for |z| <= d,  0 otherwise.  Continuous at |z| = d.
    """
    az = np.abs(np.asarray(z, dtype=float))
    poly = (
        d * (1.0 - B + B * B / 3.0)
        - az
        + B * az * az / d
        - B * B * az**3 / (3.0 * d * d)
    )
    return np.where(az <= d, 2.0 * np.pi * Za * Zb * lB * poly, 0.0)


def build_planar_kernels_np(
    valences: Sequence[float],
    diameters: Sequence[float],
    rho_bulk: Sequence[float],
    lB: float,
    dz: float,
) -> Tuple[np.ndarray, int]:
    """
    Species-pair-resolved planar kernels sampled on the grid.

    Returns
    -------
    kernels : (n_sp, n_sp, 2*n_half+1) array
        cbar_ab(j*dz) * dz  for j = -n_half..n_half  (ready for discrete
        convolution: mu_a[i] = - sum_b sum_j kernels[a,b,j] drho_b[i-j]).
    n_half : int
        Kernel half-width in grid points (covers the largest pair diameter).
    """
    n_sp = len(valences)
    kappa = math.sqrt(msa_kappa_sq(rho_bulk, valences, lB))
    d_max = max(
        0.5 * (diameters[a] + diameters[b])
        for a in range(n_sp)
        for b in range(n_sp)
    )
    n_half = int(math.ceil(d_max / dz)) + 1
    z = np.arange(-n_half, n_half + 1) * dz

    kernels = np.zeros((n_sp, n_sp, 2 * n_half + 1))
    for a in range(n_sp):
        for b in range(n_sp):
            d_ab = 0.5 * (diameters[a] + diameters[b])
            B_ab = msa_B_parameter(kappa * d_ab)
            kernels[a, b] = (
                cbar_planar_np(z, d_ab, B_ab, lB, valences[a], valences[b]) * dz
            )
    return kernels, n_half


def mu_ec_planar_np(
    rho: np.ndarray,
    valences: Sequence[float],
    diameters: Sequence[float],
    rho_bulk: Sequence[float],
    lB: float,
    dz: float,
    rho_pad_left: Optional[Sequence[float]] = None,
    rho_pad_right: Optional[Sequence[float]] = None,
    kernels: Optional[Tuple[np.ndarray, int]] = None,
) -> np.ndarray:
    """
    mu_a^EC(z) = - sum_b I dz' cbar_ab(z-z') [rho_b(z') - rho_b^bulk]   [kT]

    Parameters
    ----------
    rho : (n_sp, nx) array
        Species densities on the domain.
    rho_pad_left, rho_pad_right : per-species pad densities outside the
        domain.  Defaults: left = 0 (hard wall behind z=0, i.e.
        drho = -rho_bulk), right = rho_bulk (reservoir, drho = 0).
    kernels : optional precomputed output of :func:`build_planar_kernels_np`.

    Returns
    -------
    (n_sp, nx) array of mu^EC in kT units.
    """
    rho = np.atleast_2d(np.asarray(rho, dtype=float))
    n_sp, nx = rho.shape
    rho_b = np.asarray(rho_bulk, dtype=float)
    if rho_pad_left is None:
        rho_pad_left = np.zeros(n_sp)
    if rho_pad_right is None:
        rho_pad_right = rho_b.copy()
    rho_pad_left = np.asarray(rho_pad_left, dtype=float)
    rho_pad_right = np.asarray(rho_pad_right, dtype=float)

    if kernels is None:
        kern, n_half = build_planar_kernels_np(
            valences, diameters, rho_bulk, lB, dz
        )
    else:
        kern, n_half = kernels

    # Padded density deviations (linear, non-circular convolution)
    drho_pad = np.empty((n_sp, nx + 2 * n_half))
    for b in range(n_sp):
        drho_pad[b, :n_half] = rho_pad_left[b] - rho_b[b]
        drho_pad[b, n_half : n_half + nx] = rho[b] - rho_b[b]
        drho_pad[b, n_half + nx :] = rho_pad_right[b] - rho_b[b]

    mu = np.zeros((n_sp, nx))
    for a in range(n_sp):
        acc = np.zeros(nx + 2 * n_half)
        for b in range(n_sp):
            # kernels are even in z -> convolve == correlate
            acc += np.convolve(drho_pad[b], kern[a, b], mode="same")
        mu[a] = -acc[n_half : n_half + nx]
    return mu


def f_corr_planar_np(
    rho: np.ndarray,
    valences: Sequence[float],
    diameters: Sequence[float],
    rho_bulk: Sequence[float],
    lB: float,
    dz: float,
    **kwargs,
) -> float:
    """
    Correlation free energy per unit area (kT units) over the domain:

        F_corr / A = -(1/2) sum_ab II dz dz' drho_a cbar_ab drho_b
                   = +(1/2) sum_a I dz drho_a(z) mu_a^EC(z)
    """
    rho = np.atleast_2d(np.asarray(rho, dtype=float))
    rho_b = np.asarray(rho_bulk, dtype=float)
    mu = mu_ec_planar_np(
        rho, valences, diameters, rho_bulk, lB, dz, **kwargs
    )
    drho = rho - rho_b[:, None]
    return 0.5 * float(np.sum(drho * mu)) * dz


class MSANonlocalPlanar:
    """Stateful NumPy wrapper around the planar nonlocal-MSA Δc^EC kernel.

    Precomputes the species-pair kernels once, then evaluates
    μ_a^EC(z) = −Σ_b ∫ c̄_ab(z−z′)[ρ_b(z′)−ρ_b^bulk] dz′ (kT units) on each
    call. Provided for callers that want an object with a ``delta_mu`` method
    (e.g. the Dean-2021 space-charge harness); JAX users should prefer
    :class:`NonlocalMSA1D` / :func:`make_mu_ec_1d`.
    """

    def __init__(self, dz, lB, valences, diameters, bulk_densities):
        self.dz = float(dz)
        self.lB = float(lB)
        self.valences = list(valences)
        self.diameters = list(diameters)
        self.rho_bulk = list(bulk_densities)
        self._kernels = build_planar_kernels_np(
            self.valences, self.diameters, self.rho_bulk, self.lB, self.dz
        )

    def delta_mu(self, densities, rho_pad_left=None, rho_pad_right=None):
        """β·Δμ^EC for densities shaped (n_sp, nx) or (nx,); same shape out."""
        arr = np.asarray(densities, dtype=float)
        rho = np.atleast_2d(arr)
        mu = mu_ec_planar_np(
            rho, self.valences, self.diameters, self.rho_bulk,
            self.lB, self.dz, rho_pad_left=rho_pad_left,
            rho_pad_right=rho_pad_right, kernels=self._kernels,
        )
        return mu.reshape(arr.shape)


# ============================================================================
# JAX API (defined only when JAX is available)
# ============================================================================

if _HAS_JAX:

    class NonlocalMSA1D(eqx.Module):
        """
        Nonlocal MSA electrostatic-correlation functional, planar 1D slab.

        Species-pair-resolved kernels are precomputed at construction (bulk
        quantities are constants of the functional), stored as rFFTs on a
        zero-padded grid, so evaluation is a batch of FFT convolutions —
        JIT/grad-compatible and GPU-friendly.

        Example
        -------
        >>> msa = NonlocalMSA1D(nx=256, dz=0.05, valences=(1.0, -1.0),
        ...                     diameters=(1.0, 1.0), rho_bulk=(0.3, 0.3),
        ...                     lB=2.985)
        >>> mu = msa.chemical_potential(rho)      # rho: (n_sp, nx) -> (n_sp, nx)
        >>> F = msa.free_energy(rho)              # kT per unit area
        """

        kernel_fft: jnp.ndarray  # (n_sp, n_sp, n_rfft) complex
        rho_bulk: jnp.ndarray  # (n_sp,)
        drho_pad_left: jnp.ndarray  # (n_sp,) deviation value behind z<0
        drho_pad_right: jnp.ndarray  # (n_sp,) deviation value beyond z>L
        dz: float = eqx.field(static=True)
        nx: int = eqx.field(static=True)
        n_half: int = eqx.field(static=True)
        n_pad: int = eqx.field(static=True)

        def __init__(
            self,
            nx: int,
            dz: float,
            valences: Sequence[float],
            diameters: Sequence[float],
            rho_bulk: Sequence[float],
            lB: float,
            rho_pad_left: Optional[Sequence[float]] = None,
            rho_pad_right: Optional[Sequence[float]] = None,
        ):
            n_sp = len(valences)
            kern, n_half = build_planar_kernels_np(
                valences, diameters, rho_bulk, lB, dz
            )
            n_pad = nx + 2 * n_half

            # FFT-wrap layout on padded grid: index j (j>=0) and N-j (j<0)
            kern_wrap = np.zeros((n_sp, n_sp, n_pad))
            for j in range(n_half + 1):
                kern_wrap[:, :, j] += kern[:, :, n_half + j]
                if j > 0:
                    kern_wrap[:, :, n_pad - j] += kern[:, :, n_half - j]

            self.kernel_fft = jnp.asarray(
                np.fft.rfft(kern_wrap, axis=-1)
            )
            rb = np.asarray(rho_bulk, dtype=float)
            pl = np.zeros(n_sp) if rho_pad_left is None else np.asarray(
                rho_pad_left, dtype=float
            )
            pr = rb.copy() if rho_pad_right is None else np.asarray(
                rho_pad_right, dtype=float
            )
            self.rho_bulk = jnp.asarray(rb)
            self.drho_pad_left = jnp.asarray(pl - rb)
            self.drho_pad_right = jnp.asarray(pr - rb)
            self.dz = float(dz)
            self.nx = int(nx)
            self.n_half = int(n_half)
            self.n_pad = int(n_pad)

        def _delta_rho_padded(self, rho: jnp.ndarray) -> jnp.ndarray:
            drho = rho - self.rho_bulk[:, None]
            left = jnp.broadcast_to(
                self.drho_pad_left[:, None], (rho.shape[0], self.n_half)
            )
            right = jnp.broadcast_to(
                self.drho_pad_right[:, None], (rho.shape[0], self.n_half)
            )
            return jnp.concatenate([left, drho, right], axis=1)

        def chemical_potential(self, rho: jnp.ndarray) -> jnp.ndarray:
            """mu_a^EC(z) = - sum_b (cbar_ab * drho_b)(z)   [kT units].

            Parameters
            ----------
            rho : (n_sp, nx) species densities.
            """
            drho_pad = self._delta_rho_padded(rho)
            drho_fft = jnp.fft.rfft(drho_pad, axis=-1)  # (n_sp, n_rfft)
            # mu_fft[a] = sum_b K[a,b] * drho_fft[b]
            mu_fft = jnp.einsum("abk,bk->ak", self.kernel_fft, drho_fft)
            mu_pad = jnp.fft.irfft(mu_fft, n=self.n_pad, axis=-1)
            return -mu_pad[:, self.n_half : self.n_half + self.nx]

        def free_energy(self, rho: jnp.ndarray) -> jnp.ndarray:
            """F_corr per unit area over the domain (kT units)."""
            mu = self.chemical_potential(rho)
            drho = rho - self.rho_bulk[:, None]
            return 0.5 * jnp.sum(drho * mu) * self.dz

        # Alias so the module quacks like the other cdft functionals
        __call__ = chemical_potential

    def make_mu_ec_1d(
        nx: int,
        dx: float,
        lB_star: float,
        valence: float,
        rho_bulk: float,
        d: float = 1.0,
        rho_bulk_right: float = 0.0,
    ):
        """
        Convenience factory for the symmetric binary (z:-z, equal d) case
        used by the DDFT module (reduced units, sigma = 1).

        Because Dc_ab is proportional to Z_a Z_b with a single pair diameter,
        the functional couples only to the local charge deviation:

            mu_+/-(z) = -/+ z I dz' k(z-z') [ z (rho_+ - rho_-) ](z')

        with k the unit-charge planar kernel.  Wall/reservoir padding of the
        *charge* deviation is zero on both sides for a symmetric electrolyte
        (behind a wall drho_+ = drho_- = -rho_b cancels; a reservoir has
        drho = 0), so plain zero-padding is exact here.

        Parameters
        ----------
        nx, dx : grid size and spacing.
        lB_star : reduced Bjerrum length l_B/sigma.
        valence : |z|.
        rho_bulk : bulk density of ONE species.
        d : ion diameter in reduced units (default 1).
        rho_bulk_right : unused for charge padding (kept for signature parity
            with the other boundary-correct convolution factories).

        Returns
        -------
        Jitted ``f(rho_plus, rho_minus) -> (mu_plus, mu_minus)`` in kT units.
        """
        z = float(valence)
        kappa = math.sqrt(
            msa_kappa_sq([rho_bulk, rho_bulk], [z, -z], lB_star)
        )
        B = msa_B_parameter(kappa * d)

        n_half = int(math.ceil(d / dx)) + 1
        n_pad = nx + 2 * n_half
        k_wrap = np.zeros(n_pad)
        for j in range(n_half + 1):
            val = float(cbar_planar_np(np.array([j * dx]), d, B, lB_star)[0]) * dx
            k_wrap[j] += val
            if j > 0:
                k_wrap[n_pad - j] += val
        kernel_fft = jnp.asarray(np.fft.rfft(k_wrap))
        zeros_pad = jnp.zeros(n_half)

        @jit
        def _mu_ec(rho_plus: jnp.ndarray, rho_minus: jnp.ndarray):
            # charge deviation (bulk is neutral -> deviation == actual)
            q_dev = z * (rho_plus - rho_minus)
            q_ext = jnp.concatenate([zeros_pad, q_dev, zeros_pad])
            conv = jnp.fft.irfft(jnp.fft.rfft(q_ext) * kernel_fft, n=n_pad)
            phi_ec = conv[n_half : n_half + nx]
            mu_plus = -z * phi_ec
            mu_minus = +z * phi_ec
            return mu_plus, mu_minus

        return _mu_ec
