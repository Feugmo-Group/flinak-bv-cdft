# DDFT - Dynamic Density Functional Theory Package

A comprehensive JAX-based implementation for simulating ion transport in electrochemical systems using Dynamic Density Functional Theory.

## Features

### Core Methods
- **DDFT (Dynamic DFT)**: Full implementation with FMT hard-sphere and MSA electrostatic correlations
- **PNP (Poisson-Nernst-Planck)**: Classical mean-field theory
- **MPNP (Modified PNP)**: Bikerman lattice-gas steric correction

### Time Integration
- Explicit methods: Euler, Heun (RK2), RK4
- Implicit methods: Backward Euler, Crank-Nicolson
- BDF methods (1st and 2nd order)
- Adaptive time stepping with error control
- Operator splitting (Strang splitting for advection-diffusion)

### Neural Network Enhancement
- `NeuralFunctional`: Learn corrections to classical DFT functionals
- `NeuralDensityFunctional`: Learn free energy functional directly
- `DeepONet`: Operator learning for solution surrogates
- Physics-informed training with conservation constraints

### Autodiff Utilities
- Jacobian computation (forward/reverse mode)
- Sensitivity analysis (parameter gradients)
- Hessian computation
- Newton-Raphson solver with autodiff
- Implicit differentiation

### Configuration Management
- Hydra/OmegaConf integration
- Preset configurations for common scenarios
- YAML file support
- CLI parameter override

## Installation

```bash
pip install jax jaxlib equinox diffrax optax hydra-core omegaconf matplotlib scipy
```

## Quick Start

### Simple Simulation

```python
from ionax.ddft.implicit_solver import DDFTParams, ImplicitDDFTSolver

# Create parameters
params = DDFTParams(
    L=24.0,           # Cell width [σ]
    nx=256,           # Grid points
    rho_bulk=0.125,   # Bulk density [σ⁻³]
    psi_left=10.0,    # Left electrode potential [kT/e]
    psi_right=-10.0,  # Right electrode potential [kT/e]
    t_final=20.0,     # Final time [τD]
    dt=0.1,           # Time step [τD]
)

# Run simulation
solver = ImplicitDDFTSolver(params)
results = solver.run()

# Access results
times = results['times']
rho_plus = results['rho_plus']  # Shape: (n_times, nx)
psi = results['psi']            # Electrostatic potential
charge = results['charge']      # Surface charge vs time
```

### Using Configuration Files

```python
from ionax.ddft.configs import get_preset_config, DDFTConfig

# Use preset
cfg = get_preset_config('paper_fig2')

# Or create custom
cfg = DDFTConfig()
cfg.system.L = 24.0
cfg.system.psi_left = 10.0
cfg.time.t_final = 20.0
cfg.solver.include_correlations = True

# Save/load configs
from ionax.ddft.configs import save_config, load_config
save_config(cfg, 'my_config.yaml')
cfg = load_config('my_config.yaml')
```

### Method Comparison

```python
from ionax.ddft.implicit_solver import run_comparison

# Compare DDFT, PNP, and MPNP
results = run_comparison()

# Results is dict with keys: 'ddft', 'pnp', 'mpnp'
for method, res in results.items():
    print(f"{method}: final ρ+ range = [{res['rho_plus'][-1].min():.4f}, {res['rho_plus'][-1].max():.4f}]")
```

### Parameter Sweep

```python
from ionax.ddft import parameter_sweep, DDFTConfig

# Sweep over voltages
voltages = [2, 5, 10, 15, 20]
results = parameter_sweep('psi_left', voltages)

# Each result has param_value attached
for res in results:
    print(f"ψ₀ = {res['param_value']}: τ ≈ {res['tau_RC']:.2f}")
```

## Physical Model

### Governing Equations

**DDFT Evolution:**
```
∂ρᵢ/∂t = ∇·[Dᵢρᵢ∇(δF/δρᵢ)]
```

**Electrochemical Potential:**
```
μᵢ = kT ln(ρᵢ) + zᵢeψ + μᴴˢ + μᴹˢᴬ + Vᵉˣᵗ
```

**Poisson Equation:**
```
∇²ψ = -4πlB Σᵢ zᵢρᵢ
```

### Free Energy Contributions

| Term | Description | Model |
|------|-------------|-------|
| F_id | Ideal gas | kT ∫ρ(ln ρ - 1) |
| F_ext | External | ∫ρV_ext |
| F_hs | Hard-sphere | Carnahan-Starling / FMT |
| F_el | Electrostatic | Mean-field + MSA |

### Reduced Units

| Quantity | Unit |
|----------|------|
| Length | σ (ion diameter) |
| Energy | kT |
| Potential | kT/e |
| Time | τD = σ²/D |
| Density | σ⁻³ |

## Package Structure

```
ionax/ddft/
├── __init__.py
├── core.py                 # Core equations and functionals
├── simulator.py            # High-level simulator interface
├── implicit_solver.py      # Stable implicit solver
├── solvers/
│   ├── __init__.py
│   └── time_integration.py # Time stepping methods
├── nn/
│   ├── __init__.py
│   └── neural_functionals.py  # Neural network models
├── utils/
│   ├── __init__.py
│   └── autodiff.py         # Autodiff utilities
└── configs/
    ├── __init__.py
    └── config.py           # Hydra configuration
```

## Generated Figures (Jiang et al. 2014)

| Figure | Description |
|--------|-------------|
| 2 | 3D cation density evolution during charging |
| 3 | Local anion density vs time at different positions |
| 4 | Density profiles at different voltages |
| 5 | Potential profiles at different voltages |
| 6 | DDFT vs PNP vs MPNP comparison |
| 7 | Detailed comparison near electrodes |
| 8 | Surface charge relaxation |
| 10 | Charge relaxation vs cell width |
| 11 | Response time vs cell width |

## References

1. Jiang et al. (2014) "Time-dependent density functional theory for ion diffusion in electrochemical systems" J. Phys.: Condens. Matter 26 284102

2. Roth (2010) "Fundamental measure theory for hard-sphere mixtures" J. Phys.: Condens. Matter 22 063102

3. Waisman & Lebowitz (1972) "Mean spherical model integral equation for charged hard spheres" J. Chem. Phys. 56 3086

## License

MIT License
