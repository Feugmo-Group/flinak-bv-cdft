"""Hydra / OmegaConf structured config schemas for ionax.

Every tunable parameter is declared here as a typed dataclass.  Hydra merges
these defaults with the YAML files under ``configs/`` and any CLI flags, giving
a single validated ``cfg`` object at startup.

Usage in a run script::

    import hydra
    from omegaconf import DictConfig
    from ionax.conf_schema import register_configs

    register_configs()   # call once before @hydra.main

    @hydra.main(config_path="../../configs", config_name="config", version_base=None)
    def main(cfg: DictConfig) -> None:
        from ionax.compute_config import ComputeConfig
        compute = ComputeConfig.from_omegaconf(cfg.compute)
        compute.enable_jax_x64()
        compute.apply_jax_device()
        ...

CLI overrides (examples)::

    ionax compute=cuda_float32
    ionax system.temperature=240
    ionax system.grid.n_b=150
    ionax solver.gummel.lambda_density=0.10
    ionax solver.newton_krylov.gmres_restart=50
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List


# ─────────────────────────────────────────────────────────────────────────────
# Compute backend
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class ComputeSchema:
    use_warp:    bool = False
    warp_device: str  = "cpu"
    jax_device:  str  = "cpu"
    dtype:       str  = "float64"


# ─────────────────────────────────────────────────────────────────────────────
# Grid and lattice
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class GridSchema:
    n_a:       int = 2
    n_b:       int = 10
    n_c:       int = 5
    pts_per_a: int = 16
    pts_per_b: int = 1
    pts_per_c: int = 16


@dataclass
class LatticeSchema:
    a: float = 1.053   # nm
    b: float = 0.612   # nm
    c: float = 0.493   # nm


# ─────────────────────────────────────────────────────────────────────────────
# Species
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SpeciesLiSchema:
    name:          str   = "Li+"
    valence:       int   = 1
    diameter:      float = 0.060       # nm
    bulk_density:  float = 6.02e-5     # nm⁻³
    D0:            float = 1.2256e-6   # cm²/s
    E_a:           float = 0.0286      # eV
    n_arrhenius:   float = -0.7796


@dataclass
class SpeciesElecSchema:
    name:             str   = "e-"
    valence:          int   = -1
    diameter:         float = 0.001    # nm
    bulk_density:     float = 6.02e-5  # nm⁻³
    diffusion_coeff:  float = 1.0e-6   # cm²/s


# ─────────────────────────────────────────────────────────────────────────────
# Fixed charge and interactions
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class FixedChargeSchema:
    surface_density: float = 0.10   # nm⁻²


@dataclass
class WellDepthsSchema:
    I0:      float = 0.21   # eV
    II0:     float = 0.17   # eV
    IIstar:  float = 0.17   # eV


# ─────────────────────────────────────────────────────────────────────────────
# System (physical parameters)
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class SystemSchema:
    name:              str   = "lipon"
    temperature:       float = 300.0    # K
    applied_voltage:   float = 0.01     # V
    dielectric:        float = 16.6
    bc_activation_eV:  float = 0.0      # eV; 0 = T-independent BC
    bc_t_ref_K:        float = 300.0    # K
    gamma_sw:          float = 1.2
    grid:              GridSchema       = field(default_factory=GridSchema)
    lattice:           LatticeSchema    = field(default_factory=LatticeSchema)
    li:                SpeciesLiSchema  = field(default_factory=SpeciesLiSchema)
    elec:              SpeciesElecSchema = field(default_factory=SpeciesElecSchema)
    fixed_charge:      FixedChargeSchema = field(default_factory=FixedChargeSchema)
    well_depths:       WellDepthsSchema  = field(default_factory=WellDepthsSchema)


# ─────────────────────────────────────────────────────────────────────────────
# Solvers
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class GummelSchema:
    _target_:          str   = "ionax.solvers.gummel.GummelSolver"
    max_iterations:    int   = 500
    tolerance_potential: float = 1.0e-6
    tolerance_density:   float = 1.0e-5
    verbose:           bool  = True
    save_history:      bool  = True
    history_interval:  int   = 5
    lambda_potential:  float = 0.2
    lambda_density:    float = 1.0


@dataclass
class NewtonKrylovSchema:
    _target_:          str   = "ionax.solvers.newton_krylov.NewtonKrylovSolver"
    max_iter:          int   = 1500
    tol_rho:           float = 1.0e-5
    gmres_maxiter:     int   = 100
    gmres_restart:     int   = 30
    gmres_tol:         float = 1.0e-4
    max_backtrack:     int   = 10
    fd_epsilon:        float = 1.0e-7
    verbose:           bool  = True


# ─────────────────────────────────────────────────────────────────────────────
# Logging and output
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class WandbSchema:
    enabled:              bool = False
    project:              str  = "ionax"
    entity:               str  = ""
    tags:                 List[str] = field(default_factory=list)
    log_density_profiles: bool = True


@dataclass
class PlottingSchema:
    save_figures:   bool = False
    figure_format:  str  = "png"
    dpi:            int  = 150


# ─────────────────────────────────────────────────────────────────────────────
# Top-level composed schema
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class IonaxConfig:
    compute:  ComputeSchema  = field(default_factory=ComputeSchema)
    system:   SystemSchema   = field(default_factory=SystemSchema)
    solver:   GummelSchema   = field(default_factory=GummelSchema)
    wandb:    WandbSchema    = field(default_factory=WandbSchema)
    plotting: PlottingSchema = field(default_factory=PlottingSchema)
    output_dir: str = "outputs"


# ─────────────────────────────────────────────────────────────────────────────
# ConfigStore registration
# ─────────────────────────────────────────────────────────────────────────────

def register_configs() -> None:
    """Register all structured configs in Hydra's ConfigStore.

    Call **once** before ``@hydra.main`` in every run script::

        from ionax.conf_schema import register_configs
        register_configs()

        @hydra.main(config_path="../../configs", config_name="config", version_base=None)
        def main(cfg): ...

    After registration Hydra validates every YAML key against these schemas at
    startup, catching typos before any computation runs.
    """
    from hydra.core.config_store import ConfigStore
    cs = ConfigStore.instance()

    cs.store(name="base_config", node=IonaxConfig)

    cs.store(group="compute", name="base_compute",   node=ComputeSchema)
    cs.store(group="system",  name="base_system",    node=SystemSchema)
    cs.store(group="solver",  name="gummel",         node=GummelSchema)
    cs.store(group="solver",  name="newton_krylov",  node=NewtonKrylovSchema)
    cs.store(group="wandb",   name="base_wandb",     node=WandbSchema)
    cs.store(group="plotting",name="base_plotting",  node=PlottingSchema)
