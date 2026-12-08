"""Figures for the BV-cDFT deep-dive deck. numpy + matplotlib only.

Everything is either (a) a stored result of the ionax-bvtddft-corrosion repo (results/bvddft,
examples/.../data), or (b) a direct evaluation of a formula that the code or the manuscript
defines (marked in each docstring), or (c) a labelled toy (Anderson, stiff stability).
No data are invented.
"""
import json, importlib.util, math, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = str(__import__("pathlib").Path(__file__).resolve().parents[3])
RES = REPO + "/results/bvddft/chan2024/"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "deep")
os.makedirs(OUT, exist_ok=True)

# deck colours
GOLD = "#C8960A"; GOLDLT = "#F5C400"; BLUE = "#003E7E"; CHAR = "#141828"
RED = "#D22D1E"; GREEN = "#00A046"; PURPLE = "#A046B4"; GREY = "#6E7280"
plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
    "axes.edgecolor": CHAR, "axes.labelcolor": CHAR, "xtick.color": CHAR, "ytick.color": CHAR,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150,
    "font.family": "sans-serif", "pdf.fonttype": 42,
})

# --- load the numpy twins of the nonlocal MSA kernels straight from the repo (no JAX needed)
spec = importlib.util.spec_from_file_location("msa_nonlocal", REPO + "/src/ionax/cdft/msa_nonlocal.py")
msa = importlib.util.module_from_spec(spec); __import__("sys").modules["msa_nonlocal"] = msa; spec.loader.exec_module(msa)

# --- FLiNaK, as in manuscript sections/model.tex
KB_EV = 8.617333262e-5
T = 873.15
KT_EV = KB_EV * T                       # 0.07525 eV
NAMES = ["Li+", "Na+", "K+", "F-"]
Z = np.array([1.0, 1.0, 1.0, -1.0])
SIG = np.array([0.152, 0.204, 0.276, 0.266])          # nm, diameters (model.tex)
NA = 6.02214076e23
cF = 49.26                                             # mol/L (model.tex)
rhoF = cF * NA * 1e-24                                 # nm^-3
RHO_B = np.array([0.465, 0.115, 0.42, 1.0]) * rhoF     # 46.5-11.5-42 mol %, cations sum to F
E2_NM = 1.4399645                                      # e^2/(4 pi eps0) in eV nm


def lB_of(eps):
    return E2_NM / (eps * KT_EV)                       # nm


LB2 = lB_of(2.0); LB5 = lB_of(5.0)
ETA = float(np.sum(np.pi / 6 * RHO_B * SIG ** 3))
KAPPA2 = 4 * np.pi * LB2 * float(np.sum(RHO_B * Z ** 2))
KAPPA = math.sqrt(KAPPA2)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight")
    plt.close(fig)


def numbers():
    d = dict(lB2=LB2, lB5=LB5, eta=ETA, rho_b=RHO_B.tolist(), kappa=KAPPA, debye_nm=1 / KAPPA)
    json.dump(d, open(os.path.join(OUT, "numbers.json"), "w"), indent=1)
    print({k: v for k, v in d.items() if k != "rho_b"})


# ---------------------------------------------------------------- 1. Poisson-Boltzmann (point ions)
def pb_point(psi0, zgrid):
    """Multi-species PB for point ions at a wall (first integral of Poisson + Boltzmann).
    psi in units of kT/e. d psi/dz = -sign(psi0) sqrt(8 pi lB sum rho_b (exp(-Z psi) - 1))."""
    # integrate z(psi) by quadrature: dz = -dpsi / sqrt(2 * 4 pi lB * S(psi))
    sgn = np.sign(psi0)
    psis = np.linspace(psi0, 0.0, 200001)[:-1]
    S = np.sum(RHO_B[:, None] * (np.exp(-Z[:, None] * psis[None, :]) - 1.0), axis=0)
    g = np.sqrt(np.maximum(2 * 4 * np.pi * LB2 * S, 1e-300))
    dpsi = np.diff(np.concatenate([psis, [0.0]]))
    z = np.cumsum(np.abs(dpsi) / g)
    z = np.concatenate([[0.0], z[:-1]])
    return z, psis


def fig_pb():
    fig, ax = plt.subplots(1, 3, figsize=(9.2, 2.7))
    for U, col in zip([0.1, 0.3, 0.5], [BLUE, GOLD, RED]):
        psi0 = U / KT_EV
        z, psi = pb_point(psi0, None)
        ax[0].plot(z, psi * KT_EV, color=col, label=f"U = {U:.1f} V")
        if U == 0.5:
            zs, ps = z, psi
    ax[0].axvline(1 / KAPPA, color=GREY, ls=":", lw=1)
    ax[0].text(1 / KAPPA * 1.15, 0.45, r"$\lambda=1/\kappa$", color=GREY, fontsize=8, va="top")
    ax[0].set_xlim(0, 0.1); ax[0].set_xlabel("z (nm)"); ax[0].set_ylabel(r"$\varphi(z)$ (V)")
    ax[0].legend(frameon=False, loc="upper right", bbox_to_anchor=(1.0, 0.85))
    ax[0].set_title("potential, point ions")
    # densities at 0.5 V
    for i, col in zip([3, 0, 2, 1], [RED, BLUE, GREEN, PURPLE]):
        rho = RHO_B[i] * np.exp(-Z[i] * ps)
        ax[1].semilogy(zs, rho, color=col, label=NAMES[i])
    ax[1].axhline(math.sqrt(2) / SIG[3] ** 3, color=CHAR, ls="--", lw=1)
    ax[1].text(0.098, math.sqrt(2) / SIG[3] ** 3 * 1.5, r"F$^-$ close packing $\sqrt{2}/d^3$ (75 nm$^{-3}$)",
               fontsize=7, ha="right", color=CHAR)
    ax[1].set_xlim(0, 0.1); ax[1].set_ylim(1, 1e6)
    ax[1].set_xlabel("z (nm)"); ax[1].set_ylabel(r"$\rho_i(z)$ (nm$^{-3}$)")
    ax[1].legend(frameon=False, ncol=2, loc="upper right", bbox_to_anchor=(1.0, 0.86)); ax[1].set_title("densities at U = 0.5 V")
    # contact density vs U
    Us = np.linspace(0.0, 1.0, 101)
    rc = RHO_B[3] * np.exp(Us / KT_EV)
    ax[2].semilogy(Us, rc, color=RED)
    ax[2].axhline(math.sqrt(2) / SIG[3] ** 3, color=CHAR, ls="--", lw=1)
    ax[2].set_xlabel("U (V)"); ax[2].set_ylabel(r"F$^-$ density at the wall (nm$^{-3}$)")
    ax[2].set_title(r"$\rho_{\rm F}(0)=\rho_b\,e^{U/k_BT}$")
    ax[2].set_ylim(10, 1e12)
    fig.tight_layout()
    save(fig, "pb_profiles.pdf")
    # numbers for the slides
    z, psi = pb_point(0.5 / KT_EV, None)
    print("PB contact F- density at 0.5 V (nm^-3): %.3g" % (RHO_B[3] * math.exp(0.5 / KT_EV)))
    print("PB: 10-90% decay length of potential at 0.5 V ~", z[np.argmin(abs(psi - 0.1 * psi[0]))])
    return


# ---------------------------------------------------------------- 2. lattice-gas (Bikerman-type) steric PB
def fig_steric():
    """Symmetric 1:1 stand-in with the same total ion density and eps = 2.
    n_pm = n_b e^{-+psi} / (1 - nu + nu cosh psi),  nu = 2 a^3 n_b (occupied-site fraction).
    First integral of Poisson: (dpsi/dx)^2 = (2/nu) ln(1 - nu + nu cosh psi), x in units of
    lambda_D = 1/sqrt(8 pi lB n_b)."""
    nb = 0.5 * float(np.sum(RHO_B))                    # per sign
    lamD = 1 / math.sqrt(8 * np.pi * LB2 * nb)
    nu = 0.47
    a3 = nu / (2 * nb)
    psi0 = 0.5 / KT_EV
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.7))
    psis = np.linspace(psi0, 0, 400001)[:-1]
    for lab, nuv, col, ls in [("point ions (PB)", 1e-9, RED, "-"), (r"finite size, $\nu=0.47$", nu, BLUE, "-")]:
        g = np.sqrt((2 / nuv) * np.log1p(nuv * (np.cosh(psis) - 1)))
        dpsi = np.abs(np.diff(np.concatenate([psis, [0.0]])))
        x = np.concatenate([[0], np.cumsum(dpsi / g)[:-1]])
        ncount = nb * np.exp(psis) / (1 - nuv + nuv * np.cosh(psis))     # counter-ions (psi>0 attracts negative: use e^{+psi})
        ax[0].semilogy(x * lamD, ncount, color=col, ls=ls, label=lab)
        ax[1].plot(x * lamD, psis * KT_EV, color=col, ls=ls, label=lab)
    ax[0].axhline(1 / a3, color=CHAR, ls="--", lw=1)
    ax[0].text(0.07, 1 / a3 * 1.6, r"saturation $1/a^3$", fontsize=7, ha="right")
    ax[0].set_xlim(0, 0.08); ax[0].set_ylim(5, 3e6)
    ax[0].set_xlabel("z (nm)"); ax[0].set_ylabel(r"counter-ion density (nm$^{-3}$)")
    ax[0].legend(frameon=False, fontsize=7, loc="upper right", bbox_to_anchor=(1, 0.88))
    ax[1].set_xlim(0, 0.2); ax[1].set_xlabel("z (nm)"); ax[1].set_ylabel(r"$\varphi$ (V)")
    ax[1].legend(frameon=False, fontsize=7)
    fig.tight_layout(); save(fig, "steric_profiles.pdf")
    print("lattice gas: a = %.3f nm, saturation = %.1f nm^-3 = %.2f x n_b; lambda_D = %.4f nm" % (a3 ** (1 / 3), 1 / a3, 1 / a3 / nb, lamD))


# ---------------------------------------------------------------- 3. planar White Bear hard spheres at a wall
def planar_kernels(R, dz, nh):
    zk = np.arange(-nh, nh + 1) * dz
    ins = np.abs(zk) <= R + 1e-12
    w3 = np.where(ins, np.pi * np.maximum(R ** 2 - zk ** 2, 0.0), 0.0)
    w2 = np.where(ins, 2.0 * np.pi * R, 0.0)
    w1 = np.where(ins, 0.5, 0.0)
    w0 = np.where(ins, 0.5 / R, 0.0)
    wV2 = np.where(ins, -2.0 * np.pi * zk, 0.0)
    wV1 = wV2 / (4.0 * np.pi * R)
    return np.stack([w0, w1, w2, w3, wV1, wV2])


def f3(n3):
    x = np.where(n3 < 1e-2, 0.5, n3)
    exact = (x + (1 - x) ** 2 * np.log1p(-x)) / x ** 2
    ser = 1.5 - n3 / 3 - n3 ** 2 / 12 - n3 ** 3 / 30 - n3 ** 4 / 60 - n3 ** 5 / 105
    return np.where(n3 < 1e-2, ser, exact)


def phi_wb(n):
    n0, n1, n2, n3, nV1, nV2 = n
    n3c = np.clip(n3, 0.0, 0.999)
    om = 1 - n3c
    return (-n0 * np.log(om) + (n1 * n2 - nV1 * nV2) / om
            + (n2 ** 3 - 3 * n2 * nV2 ** 2) * f3(n3c) / (36 * np.pi * om ** 2))


def g_and_dg(u):
    small = u < 1e-2
    x = np.where(small, 0.5, u)
    L = np.log1p(-x)
    N = x + (1 - x) ** 2 * L
    g = N / x ** 2
    dg = (x - 2 * (1 - x) * L) / x ** 2 - 2 * N / x ** 3
    gs = 1.5 - u / 3 - u ** 2 / 12 - u ** 3 / 30 - u ** 4 / 60 - u ** 5 / 105
    dgs = -1 / 3 - u / 6 - u ** 2 / 10 - u ** 3 / 15 - u ** 4 / 21
    return np.where(small, gs, g), np.where(small, dgs, dg)


def dphi(n):
    """Analytic dPhi_WB/dn_alpha (same Phi as phi_wb)."""
    n0, n1, n2, n3, nV1, nV2 = n
    u = np.clip(n3, 0.0, 0.999)
    om = 1 - u
    g, dg = g_and_dg(u)
    c = 1.0 / (36 * np.pi)
    h = dg / om ** 2 + 2 * g / om ** 3
    d0 = -np.log(om)
    d1 = n2 / om
    d2 = n1 / om + c * (3 * n2 ** 2 - 3 * nV2 ** 2) * g / om ** 2
    d3 = n0 / om + (n1 * n2 - nV1 * nV2) / om ** 2 + c * (n2 ** 3 - 3 * n2 * nV2 ** 2) * h
    dV1 = -nV2 / om
    dV2 = -nV1 / om - c * 6 * n2 * nV2 * g / om ** 2
    return np.array([d0, d1, d2, d3, dV1, dV2])


def hs_wall(eta, d=1.0, dz=0.005, L=8.0, iters=40000, mix=0.03, rho_init=None):
    """One-component hard spheres at a hard wall, planar White Bear, the same weights and Phi as
    ionax.bvtddft.functional1d (phi_whitebear, planar_kernels). Picard with mixing."""
    R = d / 2
    rho_b = 6 * eta / (np.pi * d ** 3)
    nh = int(np.ceil(R / dz)) + 1
    K = planar_kernels(R, dz, nh)
    N = int(L / dz)
    z = np.arange(N) * dz
    pad = nh
    inside = z < R - 1e-12
    def mu_ex(rho):
        # reservoir pad: rho_b on the right, 0 behind the wall (left)
        rp = np.concatenate([np.zeros(pad), rho, np.full(pad, rho_b)])
        n = np.array([np.convolve(rp, K[k], mode="same")[pad:pad + N] * dz for k in range(6)])
        dn = dphi(n)
        sign = np.array([1, 1, 1, 1, -1, -1.0])
        # back-convolution with the (even/odd) kernels: use correlation = conv with reversed kernel
        mu = np.zeros(N)
        dp = np.concatenate([dn[:, :1].repeat(pad, axis=1), dn, dn[:, -1:].repeat(pad, axis=1)], axis=1)
        for k in range(6):
            mu += sign[k] * np.convolve(dp[k], K[k], mode="same")[pad:pad + N] * dz
        return mu
    nb = np.array([rho_b * K[k].sum() * dz for k in range(6)])
    # bulk excess mu from the same formula with uniform density
    rho_u = np.full(N + 2 * pad, rho_b)
    nu = np.array([np.convolve(rho_u, K[k], mode="same") * dz for k in range(6)])
    du = dphi(nu)
    mu_b = sum(s * np.convolve(du[k], K[k], mode="same")[N // 2 + pad] * dz for k, s in enumerate([1, 1, 1, 1, -1, -1.0]))
    rho = np.where(inside, 0.0, rho_b) if rho_init is None else rho_init * rho_b
    for it in range(iters):
        m = mu_ex(rho)
        new = np.where(inside, 0.0, rho_b * np.exp(np.clip(-(m - mu_b), -40, 6)))
        err = np.max(np.abs(new - rho))
        rho = (1 - mix) * rho + mix * new
        if err < 1e-9 * rho_b:
            break
    return z / d, rho / rho_b, it, err


def fig_hswall():
    fig, ax = plt.subplots(1, 2, figsize=(6.8, 2.6))
    res = {}
    for eta, col in [(0.20, BLUE), (0.47, RED)]:
        z, r, it, err = hs_wall(eta, rho_init=None)
        res[eta] = (z, r, it, err)
        ax[0].plot(z, r, color=col, label=rf"$\eta={eta}$")
        cs = (1 + eta + eta ** 2 - eta ** 3) / (1 - eta) ** 3
        print("HS wall eta=%.2f: contact %.3f, contact theorem (CS) %.3f, iters %d err %.1e" % (eta, r[np.argmax(r > 0)], cs, it, err))
    ax[0].axhline(1, color=GREY, lw=0.8, ls=":")
    ax[0].set_xlim(0, 5); ax[0].set_xlabel(r"$z/d$"); ax[0].set_ylabel(r"$\rho(z)/\rho_b$")
    ax[0].legend(frameon=False)
    etas = np.linspace(0.02, 0.5, 49)
    ax[1].plot(etas, (1 + etas + etas ** 2 - etas ** 3) / (1 - etas) ** 3, color=BLUE)
    cont = []
    for eta in [0.1, 0.2, 0.3, 0.4, 0.47]:
        z, r, it, err = hs_wall(eta, iters=8000)
        cont.append((eta, r[np.argmax(r > 0)]))
    cont = np.array(cont)
    ax[1].plot(cont[:, 0], cont[:, 1], "o", color=RED, ms=4)
    ax[1].set_xlabel(r"$\eta$"); ax[1].set_ylabel(r"contact value $\rho(d/2)/\rho_b$")
    ax[1].legend(["contact theorem, Carnahan-Starling", "planar White Bear (this solver)"], frameon=False, fontsize=7)
    fig.tight_layout(); save(fig, "hs_wall.pdf")
    print(cont)


# ---------------------------------------------------------------- 4. planar weights
def fig_weights():
    R = 1.0
    z = np.linspace(-1.4, 1.4, 701)
    ins = np.abs(z) <= R
    fig, ax = plt.subplots(1, 3, figsize=(8.4, 2.3))
    ax[0].plot(z, np.where(ins, np.pi * (R ** 2 - z ** 2), 0), color=BLUE); ax[0].set_title(r"$w_3(z)=\pi(R^2-z^2)$")
    ax[1].plot(z, np.where(ins, 2 * np.pi * R, 0), color=GOLD, label=r"$w_2=2\pi R$")
    ax[1].plot(z, np.where(ins, 2.0, 0) * 0.5 * np.pi * 0 + np.where(ins, 0.5, 0) * 2 * np.pi * 0, alpha=0)
    ax[1].plot(z, np.where(ins, 0.5, 0), color=GREEN, label=r"$w_1=\frac{1}{2}$")
    ax[1].plot(z, np.where(ins, 0.5 / R, 0), color=PURPLE, label=r"$w_0=\frac{1}{2R}$")
    ax[1].legend(frameon=False, fontsize=7); ax[1].set_title("scalar weights")
    ax[2].plot(z, np.where(ins, -2 * np.pi * z, 0), color=RED); ax[2].set_title(r"$w_{V2}(z)=-2\pi z$")
    for a in ax:
        a.set_xlabel(r"$z/R$"); a.axhline(0, color=GREY, lw=0.5)
    fig.tight_layout(); save(fig, "planar_weights.pdf")


# ---------------------------------------------------------------- 5. MSA kernels
def fig_msa_kernels():
    d = SIG[3]                                        # F- diameter, nm
    x = KAPPA * d
    B = msa.msa_B_parameter(x)
    G = (math.sqrt(1 + 2 * x) - 1) / (2 * d)
    print("MSA restricted check: x=kappa d = %.2f, B=%.4f, Gamma=%.3f nm^-1 (1/(2Gamma)=%.4f nm), kappa/2=%.2f" % (x, B, G, 1 / (2 * G), KAPPA / 2))
    r = np.linspace(0.005, 2.0 * d, 2000)
    rd = r / d
    ZZ = -1.0       # cation-anion pair
    c_el_in = -ZZ * LB2 * (2 * B / d - (B / d) ** 2 * r)
    mf = -ZZ * LB2 / r
    c_el = np.where(r < d, c_el_in, mf)
    dc = np.where(r < d, ZZ * LB2 * (1 - B * r / d) ** 2 / r, 0.0)
    fig, ax = plt.subplots(1, 2, figsize=(7.4, 2.7))
    s = d / LB2
    ax[0].plot(rd, mf * s, color=GREY, ls="--", label=r"mean-field tail $-Z_aZ_b\,l_B/r$")
    ax[0].plot(rd, c_el * s, color=BLUE, lw=1.6, label=r"MSA $c^{\rm el}_{ab}(r)$")
    ax[0].plot(rd, dc * s, color=RED, lw=1.6, label=r"remainder $\Delta c^{\rm EC}_{ab}(r)$")
    ax[0].axvline(1, color=CHAR, lw=0.6, ls=":")
    ax[0].set_ylim(-3.0, 6)
    ax[0].set_xlabel(r"$r/d$"); ax[0].set_ylabel(r"$c(r)\,d/l_B$   ($Z_aZ_b=-1$)")
    ax[0].legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.62, 1.0))
    # planar projection
    zz = np.linspace(-1.2 * d, 1.2 * d, 1201)
    cb = msa.cbar_planar_np(zz, d, B, LB2, 1.0, 1.0)
    ax[1].plot(zz / d, cb / (2 * np.pi * LB2 * d), color=RED)
    ax[1].set_xlabel(r"$z/d$"); ax[1].set_ylabel(r"$\bar c_{ab}(z)/(2\pi Z_aZ_b\,l_B\,d)$")
    ax[1].axhline(0, color=GREY, lw=0.5)
    fig.tight_layout(); save(fig, "msa_kernels.pdf")
    return B, G


# ---------------------------------------------------------------- 6. local MSA bulk numbers
def local_msa_bulk(rho, Zv, sig, lB):
    G = math.sqrt(math.pi * lB * np.sum(rho * Zv ** 2))
    for _ in range(500):
        Gn = math.sqrt(math.pi * lB * np.sum(rho * Zv ** 2 / (1 + G * sig) ** 2))
        G = 0.5 * (G + Gn)
    return G, -Zv ** 2 * lB * G / (1 + G * sig)


def msa_numbers():
    out = {}
    for eps, lB in [(2, LB2), (5, LB5)]:
        G, mu = local_msa_bulk(RHO_B, Z, SIG, lB)
        kap = math.sqrt(4 * math.pi * lB * np.sum(RHO_B * Z ** 2))
        out[eps] = (G, mu, kap)
        print("eps=%d lB=%.2f nm kappa=%.1f nm^-1 (1/kappa=%.4f nm); local MSA Gamma=%.3f nm^-1 (1/2Gamma = %.3f nm); mu_corr/kT = %s; DH -Z^2 lB kappa/2 = %.1f" %
              (eps, lB, kap, 1 / kap, G, 1 / (2 * G), np.round(mu, 1), lB * kap / 2))
    return out


def fig_gamma():
    """Gamma(eps) and screening length vs Debye length, bulk, from the code's local MSA formula."""
    eps = np.array([2, 3, 5, 8, 10, 20, 40, 78.0])
    G = []; kap = []
    for e in eps:
        lB = lB_of(e)
        g, _ = local_msa_bulk(RHO_B, Z, SIG, lB)
        G.append(g); kap.append(math.sqrt(4 * math.pi * lB * np.sum(RHO_B * Z ** 2)))
    G = np.array(G); kap = np.array(kap)
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    ax.loglog(eps, 1 / kap, color=RED, marker="o", ms=3, label=r"Debye length $1/\kappa$")
    ax.loglog(eps, 1 / (2 * G), color=BLUE, marker="s", ms=3, label=r"MSA length $1/(2\Gamma)$")
    ax.axhspan(0.152, 0.276, color=GOLDLT, alpha=0.3, lw=0)
    ax.text(2.2, 0.205, "ion diameters", fontsize=7, va="center")
    ax.set_xlabel(r"relative permittivity $\varepsilon$"); ax.set_ylabel("length (nm)")
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout(); save(fig, "msa_lengths.pdf")


# ---------------------------------------------------------------- 7. nonlocal vs local on a stored profile
def fig_nl_local():
    d = np.load(RES + "edl_charging/edl_charging_eps2_U+0.50.npz", allow_pickle=True)
    z = d["z"]; rho = d["rho"][-1]            # last stored time (1 ns)
    # resample to a uniform grid of 0.01 nm
    dz = 0.005
    zu = np.arange(0, 3.0 + 1e-9, dz)
    ru = np.array([np.interp(zu, z, rho[i]) for i in range(4)])
    # nonlocal MSA excess mu (kT), code functions
    mu_nl = msa.mu_ec_planar_np(ru, list(Z), list(SIG), list(RHO_B), LB2, dz)
    # local MSA of the code (functional1d.msa_mu), bulk-subtracted
    G0, mub = local_msa_bulk(RHO_B, Z, SIG, LB2)
    mu_loc = np.zeros_like(ru)
    for j in range(ru.shape[1]):
        r = ru[:, j]
        G = math.sqrt(max(math.pi * LB2 * np.sum(r * Z ** 2), 0.0))
        for _ in range(80):
            Gn = math.sqrt(max(math.pi * LB2 * np.sum(r * Z ** 2 / (1 + G * SIG) ** 2), 0.0))
            G = 0.5 * (G + Gn)
        mu_loc[:, j] = -Z ** 2 * LB2 * G / (1 + G * SIG) - mub
    fig, ax = plt.subplots(1, 3, figsize=(9.2, 2.6))
    cols = [BLUE, PURPLE, GREEN, RED]
    for i in range(4):
        ax[0].plot(zu, ru[i] / RHO_B[i], color=cols[i], label=NAMES[i])
    ax[0].set_xlim(0, 1.5); ax[0].set_xlabel("z (nm)"); ax[0].set_ylabel(r"$\rho_i/\rho_{i,b}$")
    ax[0].legend(frameon=False, ncol=2, fontsize=7); ax[0].set_title("input: stored DDFT profile, 1 ns")
    ok = zu >= 0.14
    for i in range(4):
        ax[1].plot(zu[ok], mu_loc[i][ok], color=cols[i])
        ax[2].plot(zu[ok], mu_nl[i][ok], color=cols[i])
    ax[1].set_title(r"local MSA, $\beta\Delta\mu_i(z)$"); ax[2].set_title(r"nonlocal MSA, $\beta\mu_i^{\rm EC}(z)$")
    for a in ax[1:]:
        a.set_xlim(0.1, 1.5); a.set_xlabel("z (nm)"); a.axhline(0, color=GREY, lw=0.5)
    ax[1].set_ylabel(r"$k_BT$")
    fig.tight_layout(); save(fig, "nl_vs_local.pdf")
    print("nl range", mu_nl.min(), mu_nl.max(), "local", mu_loc.min(), mu_loc.max())


# ---------------------------------------------------------------- 8. closures: sigma(U) and charging profile
def fig_sigma():
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for c, col, lab in [("pb", RED, "PB (point ions, Stern gap)"), ("fmt", GOLD, "FMT only"), ("ddft", BLUE, "FMT + nonlocal MSA (cDFT)")]:
        dd = np.load(RES + f"inner/frumkin_{c}_eps2.npz", allow_pickle=True)
        ax[0].plot(dd["U"], dd["sigma"], color=col, label=lab)
        Cd = np.gradient(dd["sigma"], dd["U"])
        ax[1].plot(dd["U"], Cd, color=col)
    ax[0].axhline(0, color=GREY, lw=0.5); ax[0].axvline(0, color=GREY, lw=0.5)
    ax[0].set_xlabel("U (V)"); ax[0].set_ylabel(r"electrode charge $\sigma$ (C m$^{-2}$)")
    ax[0].legend(frameon=False, fontsize=7, loc="upper left")
    ax[1].set_xlabel("U (V)"); ax[1].set_ylabel(r"$C_d=d\sigma/dU$ (F m$^{-2}$)")
    fig.tight_layout(); save(fig, "sigma_closures.pdf")


def fig_layers():
    d = np.load(RES + "edl_charging/edl_charging_eps2_U+0.50.npz", allow_pickle=True)
    z = d["z"]; rho = d["rho"][-1]; rb = d["rho_b"]
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.6))
    cols = [BLUE, PURPLE, GREEN, RED]
    for i, n in enumerate(d["names"]):
        ax[0].plot(z, rho[i] / rb[i], color=cols[i], label=str(n))
    ax[0].set_xlim(0, 1.5); ax[0].set_xlabel("z (nm)"); ax[0].set_ylabel(r"$\rho_i/\rho_{i,b}$")
    ax[0].legend(frameon=False, ncol=2, fontsize=7)
    q = np.sum(d["Z"][:, None] * rho, axis=0)
    ax[1].plot(z, q, color=CHAR); ax[1].axhline(0, color=GREY, lw=0.5)
    ax[1].set_xlim(0, 1.5); ax[1].set_xlabel("z (nm)"); ax[1].set_ylabel(r"$\sum Z_i\rho_i$ (e nm$^{-3}$)")
    fig.tight_layout(); save(fig, "layers_1ns.pdf")


# ---------------------------------------------------------------- 9. Butler-Volmer worked example
def fig_bv():
    f = 13.3; n = 2; al = 0.5; aM = 0.2; c = 0.01
    dE = np.linspace(-0.15, 0.25, 401)
    ox = aM * np.exp((1 - al) * n * f * dE)
    red1 = 1.0 * c * np.exp(-al * n * f * dE)
    red3 = 3.0 * c * np.exp(-al * n * f * dE)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    ax[0].semilogy(dE, ox, color=RED, label="oxidation (Cr leaves)")
    ax[0].semilogy(dE, red1, color=BLUE, label=r"reduction, $F_{\rm ox}=1$")
    ax[0].semilogy(dE, red3, color=BLUE, ls="--", label=r"reduction, $F_{\rm ox}=3$")
    for x0 in [0, 0.1, 0.2]:
        ax[0].axvline(x0, color=GREY, lw=0.5, ls=":")
    ax[0].set_xlabel(r"$E-E_0$ (V)"); ax[0].set_ylabel(r"rate / $k_0$"); ax[0].set_ylim(1e-4, 20)
    ax[0].legend(frameon=False, fontsize=7, loc="upper left")
    net1 = ox - red1; net3 = ox - red3
    m = net1 > 0
    ax[1].plot(dE[m], 100 * (net1[m] - net3[m]) / net1[m], color=GOLD)
    ax[1].set_xlabel(r"$E-E_0$ (V)"); ax[1].set_ylabel("change of net rate (%)"); ax[1].set_title(r"$F_{\rm ox}$ from 1 to 3", fontsize=8)
    ax[1].set_ylim(0, 25); ax[1].set_xlim(-0.01, 0.25)
    fig.tight_layout(); save(fig, "bv_example.pdf")
    for x0 in [0, 0.1, 0.2]:
        i = np.argmin(abs(dE - x0))
        print("BV E-E0=%.2f ox %.3f red %.4f net1 %.3f net3 %.3f change %.2f%%" % (x0, ox[i], red1[i], net1[i], net3[i], 100 * (net1[i] - net3[i]) / net1[i]))


# ---------------------------------------------------------------- 10. identifiability profile
def fig_alpha():
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.7))
    ssr_min = None
    items = [("profile_none.json", "no double layer", BLUE, "-"), ("profile_pb.json", "PB", RED, "--")]
    for f, lab, col, ls in items:
        j = json.load(open(RES + "identifiability/" + f))
        rows = sorted(j["rows"], key=lambda r: r["alpha1_fixed"])
        a = np.array([r["alpha1_fixed"] for r in rows]); s = np.array([r["ssr"] for r in rows])
        if f == "profile_none.json":
            s0 = s.min(); s2 = s0 / (189 - 7)
        ax[0].semilogy(a, s, marker="o", ms=3, color=col, ls=ls, label=lab)
        print(f, "alpha range", a.min(), a.max(), "min ssr", s.min())
    ax[0].set_xlabel(r"$\alpha_1$ held fixed"); ax[0].set_ylabel(r"summed squared residual of $\log_{10}|i|$")
    ax[0].legend(frameon=False, fontsize=7)
    j = json.load(open(RES + "identifiability/profile_none.json"))
    rows = sorted(j["rows"], key=lambda r: r["alpha1_fixed"])
    a = np.array([r["alpha1_fixed"] for r in rows]); s = np.array([r["ssr"] for r in rows])
    m = (a >= 0.38) & (a <= 0.66)
    ax[1].plot(a[m], (s[m] - s0) / s2, color=BLUE, marker="o", ms=3)
    ax[1].axhline(3.84, color=RED, ls="--", lw=1); ax[1].text(0.405, 6.5, r"$\Delta\chi^2=3.84$", color=RED, fontsize=7)
    ax[1].set_xlabel(r"$\alpha_1$ held fixed"); ax[1].set_ylabel(r"$\Delta\chi^2$, no double layer")
    ax[1].set_ylim(0, 70)
    fig.tight_layout(); save(fig, "alpha_profile.pdf")
    print("s2 =", s2, " chi2 at 0.5:", (s[np.argmin(abs(a - 0.5))] - s0) / s2, " at 0.65:", (s[np.argmin(abs(a - 0.65))] - s0) / s2)


def fig_epzc():
    fig, ax = plt.subplots(figsize=(3.8, 2.7))
    base = RES + "pure_cr_lsv/epzc_profile/"
    for tag, col, lab in [("ddft_eps2", BLUE, "cDFT eps 2"), ("ddft_eps5", RED, "cDFT eps 5"), ("pb_eps2", GREEN, "PB")]:
        xs = []; ys = []
        for ep in ["0.20", "0.50", "0.80", "1.10", "1.40"]:
            fn = base + f"fit_{tag}_contact_lumped3_concentration_epzc{ep}.json"
            if not os.path.exists(fn):
                continue
            j = json.load(open(fn))
            bw = j.get("branchwise")
            xs.append(float(ep)); ys.append(j["rms_decades"])
        if xs:
            ax.semilogy(xs, ys, marker="o", ms=3, color=col, label=lab)
            print(tag, list(zip(xs, np.round(ys, 4))))
    ax.set_xlabel(r"$E_{\rm pzc}$ held fixed (V)"); ax.set_ylabel("rms misfit (decades)")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(); save(fig, "epzc_scan.pdf")


# ---------------------------------------------------------------- 11. Ni20Cr: depth, charge ratios
def fig_ni20cr():
    c = np.load(RES + "ni20cr/ni20cr_none_curves.npz")
    fig, ax = plt.subplots(1, 3, figsize=(9.2, 2.6), sharey=False)
    for a, k, V in zip(ax, ["1p75", "1p90", "2p10"], ["+1.75 V (fitted)", "+1.90 V (blind)", "+2.10 V (fitted)"]):
        t = c["t_" + k]
        a.loglog(t, c["Qdata_" + k], "o", color=CHAR, ms=3, label="data")
        a.loglog(t, c["Qfull_" + k], color=BLUE, label="full model, no DL")
        a.loglog(t, c["Qreduced_" + k], color=GOLD, ls="--", label="reduced model")
        a.set_title(V); a.set_xlabel("t (s)")
        r = c["Qfull_" + k][-1] / c["Qdata_" + k][-1]
        a.text(0.05, 0.92, "model/data at 10 ks: %.2f" % r, transform=a.transAxes, fontsize=7, va="top")
        print(k, "ratios full %.2f reduced %.2f" % (r, c["Qreduced_" + k][-1] / c["Qdata_" + k][-1]))
    ax[0].set_ylabel(r"charge $Q$ (C cm$^{-2}$)"); ax[0].legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout(); save(fig, "ni20cr_charge.pdf")


def fig_depth():
    E = np.array([1.75, 1.90, 2.10])
    meas = np.array([0.81, 10.9, 12.0]); sd = np.array([0.18, 3.45, 2.83])
    mod = np.array([1.1, 11.9, 11.9])
    fig, ax = plt.subplots(figsize=(4.0, 2.7))
    ax.errorbar(E - 0.01, meas, yerr=sd, fmt="o", color=CHAR, capsize=3, label="measured (Chan 2024, Table II)")
    ax.plot(E + 0.01, mod, "s", color=BLUE, label="model (1.75, 2.10 fitted; 1.90 blind)")
    ax.axhspan(7.5, 14.4, xmin=0.4, xmax=1, color=GOLDLT, alpha=0.25, lw=0)
    ax.text(1.775, 14.9, "any plateau 7.5 to 14.4 would pass", fontsize=7)
    ax.set_xlabel("E (V vs K$^+$/K)"); ax.set_ylabel(r"dealloyed depth after 10 ks ($\mu$m)")
    ax.set_ylim(0, 18); ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(0.0, 0.45))
    fig.tight_layout(); save(fig, "depth_test.pdf")


# ---------------------------------------------------------------- 12. toys: Anderson, stability
def fig_anderson():
    """TOY: linear fixed point x = G(x) = x - A (x - x*), A symmetric with spectrum in [0.01, 1]
    (stiff, condition number 100). Damped Picard with mixing 0.05 vs Anderson (depth 6, mixing 0.05)."""
    rng = np.random.default_rng(1)
    n = 40
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    lam = np.concatenate([[0.01, 0.02], np.linspace(0.05, 1.0, n - 2)])
    A = Q @ np.diag(lam) @ Q.T
    xs = rng.standard_normal(n)
    G = lambda x: x - A @ (x - xs)
    x0 = np.zeros(n)
    def picard(beta, K):
        x = x0.copy(); e = []
        for _ in range(K):
            e.append(np.linalg.norm(x - xs)); x = (1 - beta) * x + beta * G(x)
        return e
    def anderson(beta, m, K):
        x = x0.copy(); X = []; F = []; e = []
        for k in range(K):
            e.append(np.linalg.norm(x - xs)); g = G(x); f = g - x
            X.append(x.copy()); F.append(f.copy())
            X = X[-(m + 1):]; F = F[-(m + 1):]
            if len(F) > 1:
                dF = np.array([F[i + 1] - F[i] for i in range(len(F) - 1)]).T
                dX = np.array([X[i + 1] - X[i] for i in range(len(X) - 1)]).T
                gam, *_ = np.linalg.lstsq(dF, f, rcond=None)
                x = x + beta * f - (dX + beta * dF) @ gam
            else:
                x = x + beta * f
        return e
    K = 400
    fig, ax = plt.subplots(figsize=(3.9, 2.7))
    ax.semilogy(picard(1.0, K), color=RED, label="Picard, mixing 1")
    ax.semilogy(picard(0.05, K), color=GOLD, label="damped Picard, mixing 0.05")
    ax.semilogy(anderson(0.05, 6, K), color=BLUE, label="Anderson, depth 6, mixing 0.05")
    ax.semilogy(anderson(1.0, 6, K), color=GREEN, ls="--", label="Anderson, depth 6, mixing 1")
    ax.set_ylim(1e-12, 20)
    ax.set_xlabel("iteration"); ax.set_ylabel(r"$\|x_k-x^*\|$"); ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(); save(fig, "anderson_toy.pdf")
    print("anderson toy done")


def fig_stability():
    """Standard amplification functions on the test problem y' = lambda y, z = h lambda."""
    z = -np.logspace(-2, 4, 400)
    fig, ax = plt.subplots(figsize=(3.9, 2.7))
    ax.semilogx(-z, np.abs(1 + z), color=RED, label="explicit Euler")
    ax.semilogx(-z, np.abs((1 + z / 2) / (1 - z / 2)), color=GOLD, label="trapezoid (A-stable)")
    ax.semilogx(-z, np.abs(1 / (1 - z)), color=BLUE, label="implicit Euler (L-stable)")
    ax.axhline(1, color=GREY, lw=0.6, ls=":")
    ax.set_ylim(0, 3); ax.set_xlabel(r"$-h\lambda$ (stiffness $\times$ step)"); ax.set_ylabel(r"$|R(h\lambda)|$")
    ax.legend(frameon=False, fontsize=7, loc="upper left")
    fig.tight_layout(); save(fig, "stability_toy.pdf")


# ---------------------------------------------------------------- 13. ions to scale
def fig_species():
    from matplotlib.patches import Circle
    items = [("Li$^+$", 0.152, BLUE), ("Na$^+$", 0.204, PURPLE), ("K$^+$", 0.276, GREEN), ("F$^-$", 0.266, RED),
             ("Ni$^{2+}$", 0.138, GREY), ("Cr$^{3+}$", 0.123, GREY), ("Cr$^{2+}$", 0.160, GREY),
             ("[CrF$_6$]$^{3-}$", 0.65, GOLD), ("[NiF$_4$]$^{2-}$", 0.65, GOLD)]
    fig, ax = plt.subplots(figsize=(8.6, 2.3))
    x = 0.0
    for k, (name, d, col) in enumerate(items):
        r = d / 2
        x += r + 0.05
        ax.add_patch(Circle((x, 0), r, fc=col, ec=CHAR, alpha=0.55, lw=0.8))
        yy = -0.36 - 0.2 * (k % 2)
        ax.text(x, yy, name + " " + ("%.2f nm" % d), ha="center", va="top", fontsize=7)
        x += r + 0.05
    ax.plot([0, 1 / KAPPA], [0.43, 0.43], color=RED, lw=3)
    ax.text(1 / KAPPA + 0.02, 0.43, r"Debye length $1/\kappa=%.3f$ nm" % (1 / KAPPA), va="center", fontsize=7, color=RED)
    ax.set_xlim(-0.05, x + 0.05); ax.set_ylim(-0.75, 0.55); ax.set_aspect("equal"); ax.axis("off")
    fig.tight_layout(); save(fig, "species_scale.pdf")


# ---------------------------------------------------------------- 14. Frumkin ln F: bare vs complexes
def fig_lnF():
    fig, ax = plt.subplots(1, 3, figsize=(9.2, 2.7), sharey=False)
    names = ["Li+", "Na+", "K+", "F-", "Cr2+", "Cr3+", "Ni2+"]
    for a, (idx, title) in zip(ax[:2], [(5, r"Cr$^{3+}$ (bare ion)"), (6, r"Ni$^{2+}$ (bare ion)")]):
        for c, col, lab in [("pb", RED, "PB"), ("fmt", GOLD, "FMT"), ("ddft", BLUE, "cDFT")]:
            dd = np.load(RES + f"inner/frumkin_{c}_eps2.npz", allow_pickle=True)
            a.plot(dd["U"], np.log(dd["F"][:, idx]), color=col, label=lab)
        a.axhline(0, color=GREY, lw=0.5); a.set_xlabel("U (V)"); a.set_title(title)
    ax[0].set_ylabel(r"$\ln F_i$ (contact plane, $\varepsilon=2$)"); ax[0].legend(frameon=False, fontsize=7)
    dd = np.load(RES + "inner/frumkin_ddft_eps2_complex.npz", allow_pickle=True)
    print("complex names", dd["names"], dd["U"][:2], dd["U"][-2:])
    for k, col in [(4, BLUE), (5, RED), (6, GREEN)]:
        ax[2].plot(dd["U"], np.log(dd["F"][:, k]), color=col, label=str(dd["names"][k]))
    ax[2].axhline(0, color=GREY, lw=0.5); ax[2].set_xlabel("U (V)"); ax[2].set_title("fluoro-complexes, cDFT"); ax[2].legend(frameon=False, fontsize=7)
    fig.tight_layout(); save(fig, "lnF_closures.pdf")


# ---------------------------------------------------------------- 13. Ni20Cr: how charge and depth are built
F_CONST = 96485.33212
C_CR0 = 0.034            # mol Cr/cm3 in Ni20Cr (= 0.2 x 8.9 / 52.0 = Chan 2024's c_dep)
VT_873 = 1.380649e-23 * 873.15 / 1.602176634e-19
T_END_DATA = 9744.0      # s, last digitised point of Chan 2024 Fig. 12 (the fit samples end here)


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def reduced_np(p, E, t, step_w=0.01, rs=1.0, c_sat=5.06e-5, c0=1e-3):
    """numpy twin of reduced_Q in examples/chan2024_ni20cr_flinak/fit_ni20cr.py (closure none,
    R_s = 1 ohm cm2, no Ni area). Returns the three charges Q_I (Stage I Cr, solid-side Cottrell),
    Q_F (Stage II front, 3 F c_dep h) and Q_Ni (Ni kinetics in series with capped transport), and
    the front depth h. fig_charge_parts checks it against the stored json at 9744 s."""
    t = np.atleast_1d(np.asarray(t, float)); f = 1.0 / VT_873
    Ds, Dp = 10.0 ** p["log10_Ds"], 10.0 ** p["log10_Dp"]
    a_ni = 0.05 + 0.9 * _sig(p["alphaNi"] * 4 - 2); hm = 10.0 ** p["log10_hmin"]

    def q_sat(Ee):
        c_eq = c0 * np.exp(2 * f * (Ee - p["E0_Ni"]))
        c_lim = 1.0 / (1.0 / c_eq + 1.0 / 10.0 ** p["log10_csatNi"])
        return 4 * F_CONST * c_lim * np.sqrt(1e-5 * t / np.pi)

    def front_h(a):
        h = np.minimum(a * t / hm, np.sqrt(2 * a * t))
        for _ in range(30):
            g = h * np.sqrt(h ** 2 + hm ** 2) + hm ** 2 * np.arcsinh(h / hm) - 2 * a * t
            h = np.maximum(h - g / (2 * np.sqrt(h ** 2 + hm ** 2)), 0.0)
        return h

    def ni(Ee):
        return 2 * F_CONST * 10.0 ** p["log10_kNi"] * np.exp((1 - a_ni) * 2 * f * (Ee - p["E0_Ni"]))

    i_I = 3 * F_CONST * C_CR0 * np.sqrt(Ds / (np.pi * t)); Eeff = E * np.ones_like(t)
    for _ in range(4):                       # ohmic drop by fixed-point iteration
        a = _sig((Eeff - p["E_crit"]) / step_w) * Dp * c_sat / C_CR0
        h = front_h(a)
        i_F = 3 * F_CONST * C_CR0 * a / np.sqrt(h ** 2 + hm ** 2)
        i_Ni = 1.0 / (1.0 / ni(Eeff) + 1.0 / (0.5 * q_sat(Eeff) / t))
        Eeff = E - (i_I + i_F + i_Ni) * rs
    a = _sig((Eeff - p["E_crit"]) / step_w) * Dp * c_sat / C_CR0
    h = front_h(a)
    Q_I = 3 * F_CONST * C_CR0 * 2 * np.sqrt(Ds * t / np.pi)
    Q_F = 3 * F_CONST * C_CR0 * h
    Q_Ni = 1.0 / (1.0 / (ni(Eeff) * t) + 1.0 / q_sat(Eeff))
    return dict(t=t, Q_I=Q_I, Q_F=Q_F, Q_Ni=Q_Ni, Q=Q_I + Q_F + Q_Ni, h_um=h * 1e4,
                depth_um=Q_I / (3 * F_CONST * C_CR0) * 1e4 + h * 1e4)


def _ni20cr_fit():
    return json.load(open(RES + "ni20cr/ni20cr_none.json"))


def fig_charge_parts():
    """Q(t) of the reduced model split into its three parts, at the three holds. Printed: the
    check against the stored json (relative difference at 9744 s) and the 9744 s values."""
    j = _ni20cr_fit(); p = j["params"]
    c = np.load(RES + "ni20cr/ni20cr_none_curves.npz")
    t = np.geomspace(1.0, T_END_DATA, 300)
    plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9})
    fig, ax = plt.subplots(1, 3, figsize=(5.8, 2.65), sharey=True)
    for a, E, k, V in zip(ax, ("1.75", "1.9", "2.1"), ("1p75", "1p90", "2p10"),
                          ["+1.75 V (fitted)", "+1.90 V (blind)", "+2.10 V (fitted)"]):
        r = reduced_np(p, float(E), t); ref = j["potentials"][E]
        e = reduced_np(p, float(E), T_END_DATA)
        for key, rk in (("Q", "Q10ks_reduced"), ("Q_I", "Q_I"), ("Q_F", "Q_front"), ("Q_Ni", "Q_Ni")):
            assert abs(e[key][0] / ref[rk] - 1) < 2e-3, (E, key, e[key][0], ref[rk])
        a.loglog(c["t_" + k], c["Qdata_" + k], "o", color=CHAR, ms=2.6, label="data (Chan 2024)")
        a.loglog(t, r["Q"], color=GOLD, ls="--", lw=1.6, label="total (reduced model)")
        a.loglog(t, r["Q_Ni"], color=BLUE, lw=1.3, label=r"Ni $\to$ Ni$^{2+}$")
        a.loglog(t, r["Q_F"], color=RED, lw=1.3, label="Cr, Stage II front")
        a.loglog(t, r["Q_I"], color=GREY, lw=1.3, label="Cr, Stage I (solid-state)")
        a.set_title(V, fontsize=9); a.set_xlabel("t (s)"); a.set_ylim(3e-4, 1e3)
        print("charge parts", E, {kk: round(float(e[kk][0]), 4) for kk in ("Q_I", "Q_F", "Q_Ni", "Q", "depth_um")})
    ax[0].set_ylabel(r"charge $Q$ (C cm$^{-2}$)")
    h, l = ax[0].get_legend_handles_labels()
    fig.tight_layout(rect=[0, 0.17, 1, 1])
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7.5, handlelength=1.6, columnspacing=1.2)
    save(fig, "charge_parts.pdf")
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9})


def fig_depth_build():
    """Model dealloyed depth against time (Stage I thickness + front depth h) with the 10 ks
    measurements of Chan 2024 Table II: the layer seen in the cross-section and the depth that
    Faraday's law gives from the whole measured charge."""
    j = _ni20cr_fit(); p = j["params"]
    t = np.geomspace(1.0, 1e4, 300)
    lo = reduced_np(p, 1.75, t); hi = reduced_np(p, 2.10, t); mid = reduced_np(p, 1.90, t)
    print("depth(+1.90) vs depth(+2.10) max relative difference:", float(np.max(np.abs(mid["depth_um"] / hi["depth_um"] - 1))))
    meas = {1.75: (0.81, 0.18, 1.09, "^", 7.0e3), 1.90: (10.9, 3.45, 12.2, "o", 1.0e4),
            2.10: (12.0, 2.83, 44.9, "s", 1.45e4)}      # x offsets only for legibility: all are 10 ks values
    fig, ax = plt.subplots(figsize=(3.3, 2.75))
    ax.loglog(t, hi["depth_um"], color=BLUE, lw=1.6, label=r"model, $+1.90$ and $+2.10$ V")
    ax.loglog(t, lo["depth_um"], color=BLUE, lw=1.3, ls="--", label=r"model, $+1.75$ V")
    tg = t[t > 300]
    ax.loglog(tg, 0.055 * np.sqrt(tg), color=GREY, lw=0.8, ls=":")
    ax.text(330, 0.62, r"$\propto\sqrt{t}$", fontsize=7, color=GREY)
    for E, (w, sd, hf, mk, x) in meas.items():
        ax.errorbar(x, w, yerr=sd, fmt=mk, color=CHAR, ms=3.6, capsize=2, lw=0.9,
                    label=("measured layer" + r" ($\blacktriangle$ 1.75, $\bullet$ 1.90, $\blacksquare$ 2.10 V)") if E == 1.90 else None)
    ax.plot([2.4e4] * 3, [v[2] for v in meas.values()], "D", mfc="none", mec=RED, ms=4,
            label="Faraday depth, all charge")
    ax.set_xlim(1, 6e4); ax.set_ylim(0.035, 400)
    ax.set_xlabel("t (s)"); ax.set_ylabel(r"dealloyed depth ($\mu$m)")
    ax.legend(frameon=False, fontsize=6.2, loc="upper left", labelspacing=0.3, handlelength=1.6)
    fig.tight_layout(); save(fig, "depth_build.pdf")


if __name__ == "__main__":
    numbers()
    fig_pb(); fig_steric(); fig_weights(); fig_msa_kernels(); msa_numbers(); fig_gamma()
    fig_nl_local(); fig_sigma(); fig_layers(); fig_bv(); fig_alpha(); fig_epzc(); fig_ni20cr(); fig_depth(); fig_charge_parts(); fig_depth_build()
    fig_anderson(); fig_stability(); fig_species(); fig_lnF()
    fig_hswall()
