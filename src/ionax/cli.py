"""
Command-line interface for PNP-cDFT simulations using Hydra + wandb.

Usage
-----
    pnp-cdft                                   # defaults: lipon, T=300K
    pnp-cdft system.temperature=240            # override temperature
    pnp-cdft system.grid.n_b=150              # larger grain
    pnp-cdft wandb.enabled=true               # log to Weights & Biases
"""

import os
import sys
import time
from pathlib import Path

# 64-bit is enabled via ComputeConfig.enable_jax_x64() in main().
# Keep the env var as a fallback for subprocesses spawned by SLURM scripts.
os.environ.setdefault("JAX_ENABLE_X64", "1")

import jax
import jax.numpy as jnp
import numpy as np
import hydra
from omegaconf import DictConfig, OmegaConf

from ionax.compute_config import ComputeConfig
from ionax.conf_schema import register_configs
from ionax.core.state import Grid, Species, SystemState
from ionax.cdft.fmt import FMTVariant
from ionax.solvers import GummelSolver, SolverConfig

register_configs()

_KB_EV = 8.617333262e-5   # eV / K


# ── helpers ──────────────────────────────────────────────────────────────────

def _d_li(D0: float, E_a: float, temperature: float) -> float:
    """Arrhenius diffusion: D(T) = D0 * exp(-E_a / kT)."""
    return D0 * float(np.exp(-E_a / (_KB_EV * temperature)))


def _build_grid(cfg_sys: DictConfig) -> Grid:
    g = cfg_sys.grid
    lat = cfg_sys.lattice
    lx = g.n_a * lat.a
    ly = g.n_b * lat.b
    lz = g.n_c * lat.c
    nx = g.n_a * g.pts_per_a
    ny = g.n_b * g.pts_per_b
    nz = g.n_c * g.pts_per_c
    return Grid(nx, ny, nz, lx, ly, lz)


def _build_species(cfg_sys: DictConfig, temperature: float) -> tuple:
    li_cfg   = cfg_sys.li
    elec_cfg = cfg_sys.elec
    li = Species(
        name=li_cfg.name,
        valence=int(li_cfg.valence),
        diameter=float(li_cfg.diameter),
        diffusion_coeff=_d_li(float(li_cfg.D0), float(li_cfg.E_a), temperature),
        mass=6.94,
        bulk_density=float(li_cfg.bulk_density),
    )
    elec = Species(
        name=elec_cfg.name,
        valence=int(elec_cfg.valence),
        diameter=float(elec_cfg.diameter),
        diffusion_coeff=float(elec_cfg.diffusion_coeff),
        mass=5.49e-4,
        bulk_density=float(elec_cfg.bulk_density),
    )
    return (li, elec)


def _build_fixed_charge(grid: Grid, cfg_sys: DictConfig) -> jnp.ndarray:
    rho_fixed = float(cfg_sys.fixed_charge.surface_density)
    rho_f = jnp.zeros(grid.shape)
    rho_f = rho_f.at[:, 0, :].set(-rho_fixed / grid.dy)   # negative → attracts Li+
    return rho_f


def _build_bcs(
    grid: Grid,
    V_applied: float,
    temperature: float,
    species: tuple,
) -> tuple:
    kT_e     = _KB_EV * temperature                        # kT/e in Volts
    phi_high = jnp.ones((grid.nx, grid.nz)) * (V_applied / kT_e)
    phi_low  = jnp.zeros((grid.nx, grid.nz))
    potential_bc = {"y_low": phi_low, "y_high": phi_high}
    density_bc = {}
    for sp in species:
        rho_bulk = jnp.ones((grid.nx, grid.nz)) * sp.bulk_density
        density_bc[sp.name] = {"y_low": rho_bulk, "y_high": rho_bulk}
    return potential_bc, density_bc


def _build_well_depths(cfg_sys: DictConfig) -> dict:
    wd = cfg_sys.well_depths
    return {
        ("Li+", "I0"):     float(wd.I0),
        ("Li+", "II0"):    float(wd.II0),
        ("Li+", "IIstar"): float(wd.IIstar),
    }


# ── wandb helpers ─────────────────────────────────────────────────────────────

def _init_wandb(cfg: DictConfig):
    """Initialise wandb run if enabled; returns run or None."""
    if not cfg.wandb.enabled:
        return None
    try:
        import wandb
    except ImportError:
        print("wandb not installed — skipping logging (pip install wandb)")
        return None
    entity = cfg.wandb.entity if cfg.wandb.entity else None
    run = wandb.init(
        project=cfg.wandb.project,
        entity=entity,
        tags=list(cfg.wandb.tags) if cfg.wandb.tags else [],
        config=OmegaConf.to_container(cfg, resolve=True),
    )
    return run


def _log_history(run, history: dict):
    """Log per-iteration convergence curves."""
    if run is None or not history:
        return
    iters = history.get("iteration", [])
    err_phi = history.get("error_potential", [])
    err_rho = history.get("error_density", [])
    for i, (ep, er) in enumerate(zip(err_phi, err_rho)):
        run.log({"iter": iters[i] if i < len(iters) else i,
                 "err_phi": float(ep), "err_rho": float(er)})


def _log_profiles(run, grid: Grid, state: SystemState):
    """Log y-averaged density and potential profiles as wandb.Table."""
    if run is None:
        return
    import wandb
    rho_li_y = np.array(jnp.mean(state.densities["Li+"], axis=(0, 2)))
    phi_y    = np.array(jnp.mean(state.potential,        axis=(0, 2)))
    y_nm     = np.array(grid.y)
    table = wandb.Table(
        columns=["y_nm", "rho_Li_nm3", "phi_kTe"],
        data=[[float(y), float(r), float(p)]
              for y, r, p in zip(y_nm, rho_li_y, phi_y)],
    )
    run.log({"density_profile": table})


# ── main ─────────────────────────────────────────────────────────────────────

@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    from hydra.core.hydra_config import HydraConfig
    compute = ComputeConfig.from_omegaconf(cfg.compute)
    compute.enable_jax_x64()
    compute.apply_jax_device()
    print(f"JAX backend: {jax.default_backend()}")
    print(f"Compute:     {compute}")

    sys_cfg = cfg.system
    temperature  = float(sys_cfg.temperature)
    V_applied    = float(sys_cfg.applied_voltage)
    dielectric   = float(sys_cfg.dielectric)

    print(OmegaConf.to_yaml(cfg))

    # Build simulation objects
    grid         = _build_grid(sys_cfg)
    species      = _build_species(sys_cfg, temperature)
    fixed_charge = _build_fixed_charge(grid, sys_cfg)
    potential_bc, density_bc = _build_bcs(grid, V_applied, temperature, species)
    well_depths  = _build_well_depths(sys_cfg)

    print(f"\nGrid: {grid.nx}×{grid.ny}×{grid.nz}  ({grid.n_points:,} points)")
    print(f"Domain: {grid.lx:.3f} × {grid.ly:.3f} × {grid.lz:.3f} nm")
    print(f"T = {temperature:.0f} K   V = {V_applied} V")

    solver_cfg = cfg.solver
    config = SolverConfig(
        max_iterations=int(solver_cfg.max_iterations),
        tolerance_potential=float(solver_cfg.tolerance_potential),
        tolerance_density=float(solver_cfg.tolerance_density),
        verbose=bool(solver_cfg.verbose),
        save_history=bool(solver_cfg.save_history),
        history_interval=int(solver_cfg.history_interval),
    )

    solver = GummelSolver(
        grid=grid,
        species=species,
        config=config,
        fmt_variant=FMTVariant.WHITE_BEAR,
        well_depths=well_depths,
        potential_bc=potential_bc,
        density_bc=density_bc,
        fixed_charge=fixed_charge,
        lambda_potential=float(solver_cfg.lambda_potential),
        lambda_density=float(solver_cfg.lambda_density),
        compute=compute,
    )

    initial_state = SystemState.initialize(grid, species, temperature, dielectric)

    # wandb
    run = _init_wandb(cfg)

    t0 = time.time()
    result = solver.solve(initial_state, temperature=temperature, dielectric=dielectric)
    elapsed = time.time() - t0

    state = result.final_state
    print(f"\nConverged: {state.converged}  ({elapsed:.1f} s)")

    sigma = solver.compute_conductivity(state, V_applied, direction=1)
    print(f"σ(Li+) = {sigma.get('Li+', 0.0):.4e} S/cm")
    print(f"σ(e-)  = {sigma.get('e-',  0.0):.4e} S/cm")

    # Log to wandb
    if run is not None:
        _log_history(run, result.history or {})
        if cfg.wandb.log_density_profiles:
            _log_profiles(run, grid, state)
        run.summary.update({
            "converged":    bool(state.converged),
            "elapsed_s":    elapsed,
            "sigma_Li_Scm": float(sigma.get("Li+", 0.0)),
            "sigma_e_Scm":  float(sigma.get("e-",  0.0)),
            "temperature":  temperature,
            "n_b":          int(sys_cfg.grid.n_b),
        })
        run.finish()

    # Save output — use Hydra's runtime dir so each run gets its own subfolder.
    # In normal (non-multirun) mode this is outputs/YYYY-MM-DD/HH-MM-SS/.
    # In multirun mode (--multirun) Hydra sets it per-job automatically.
    out_dir = Path(HydraConfig.get().runtime.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Config snapshot
    with open(out_dir / "config.yaml", "w") as f:
        f.write(OmegaConf.to_yaml(cfg))

    # Results
    y_coords  = np.array(grid.y)
    rho_li_y  = np.array(jnp.mean(state.densities["Li+"], axis=(0, 2)))
    phi_y     = np.array(jnp.mean(state.potential,        axis=(0, 2)))
    save_path = out_dir / f"lipon_T{temperature:.0f}_nb{sys_cfg.grid.n_b}.npz"
    np.savez(str(save_path),
             y_coords=y_coords,
             rho_Li_y=rho_li_y,
             phi_y=phi_y,
             sigma_Li=float(sigma.get("Li+", 0.0)),
             sigma_e=float(sigma.get("e-",  0.0)),
             converged=bool(state.converged),
             elapsed_s=elapsed,
             temperature=temperature)
    print(f"\nSaved → {save_path}")

    # Optional figures
    if cfg.plotting.save_figures:
        try:
            import matplotlib.pyplot as plt
            fig, axes = plt.subplots(1, 2, figsize=(10, 4))
            axes[0].plot(y_coords, rho_li_y)
            axes[0].set_xlabel("y (nm)")
            axes[0].set_ylabel("ρ(Li+) (nm⁻³)")
            axes[0].set_title(f"Li+ density  T={temperature:.0f} K")
            axes[1].plot(y_coords, phi_y)
            axes[1].set_xlabel("y (nm)")
            axes[1].set_ylabel("φ* (kT/e)")
            axes[1].set_title("Electrostatic potential")
            fig.tight_layout()
            fig_path = out_dir / f"profiles_T{temperature:.0f}.{cfg.plotting.figure_format}"
            fig.savefig(fig_path, dpi=cfg.plotting.dpi)
            print(f"Figure → {fig_path}")
        except Exception as exc:
            print(f"[warning] Could not save figure: {exc}")


if __name__ == "__main__":
    main()
