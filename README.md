# Butler–Volmer classical DFT of Cr dissolution and Ni20Cr dealloying in molten FLiNaK

Code, scripts and figure sources for the paper "Butler–Volmer Classical Density Functional Theory of Chromium Dissolution and Ni20Cr Dealloying in Molten FLiNaK" (C. G. Tetsassi Feugmo, University of Waterloo).

This repository holds the code and the data of the paper: the digitized curves, the double-layer tables, the fit results and the MD analysis results. The manuscript is not part of this repository.

## Layout

| path | content |
|---|---|
| `src/ionax/` | the Python code, imported as `ionax`; the model of the paper is `ionax.bvddft` (Butler–Volmer cDFT), built on `ionax.cdft` (FMT and MSA functionals) |
| `configs/system/` | species, sizes and charges of the FLiNaK systems (`flinak_ni20cr.yaml`, `flinak_ni20cr_complex.yaml`) |
| `examples/chan2024_ni20cr_flinak/` | fit, table and figure scripts of the paper |
| `examples/chan2024_ni20cr_flinak/md/` | ReaxFF (LAMMPS) inputs, cell builders and analysis scripts for the Cr and Ni speciation runs; settings are in `md/MD_SETTINGS.md` |
| `examples/chan2024_ni20cr_flinak/figures/` | TikZ sources of the schematic figures and the script of the background figures |

## Install

Python 3.10 or newer. JAX runs in 64-bit mode (the scripts set this).

```bash
pip install -e ".[cpu]"        # or ".[gpu]" for CUDA 12
```

## Data

| path | content |
|---|---|
| `examples/chan2024_ni20cr_flinak/data/` | curves and tables digitized from open-access papers (Chan et al. 2023, 2024, 2025; Doniger et al. 2022) as CSV, with the digitization scripts and a `PROVENANCE.md` per paper (figure, axis calibration, number of points) |
| `results/bvddft/chan2024/` | saved calculations: double-layer tables (`inner/`, `revision3/inner/`), fitted parameters with standard errors and fitted curves for pure Cr and Ni20Cr (`pure_cr_lsv/`, `ni20cr/`, `revision3/`), polarization results, background profiles, EDL charging, and the ReaxFF analysis results (`md/`) |
| `results/bvddft/p23_jax_cd/` | differential-capacitance results |

Every figure can be redrawn from these files without rerunning the calculations. The scripts that fit or compute (rows marked "recompute" below) rewrite the files in `results/`. MD trajectories, LAMMPS logs and the ReaxFF parameter file are not stored.

## Reproduce the figures and tables

Run all commands from the repository root with `PYTHONPATH=src`. Figures from `make_figures.py` and `plot_charging_ions.py` are written to `results/bvddft/figures_jes/`; the two table scripts write `si_massbalance_table.tex` and `si_sensitivity_table.tex` to `manuscript/jes_flinak/` (created if missing). The `pdflatex` sources are compiled in `examples/chan2024_ni20cr_flinak/figures/`.

| output (file name in the paper) | script | needs |
|---|---|---|
| `fig2`, `fig3`, `fig4`, `fig5`, `fig6` | `python examples/chan2024_ni20cr_flinak/make_figures.py --figs 2 3 4 5 6` | `results/bvddft/chan2024/{inner,pure_cr_lsv,ni20cr,polarization}` |
| `fig_model`, `fig_system`, `fig1_short` | `pdflatex` on `figures/fig_model.tex`, `figures/fig_system.tex`, `figures/fig1_map_short.tex` | none |
| `fig_ladder`, `fig_loop` | `pdflatex` on `figures/cor_ladder_small.tex`, `figures/cor_optim.tex` | none (schematics) |
| `fig_charge_parts`, `fig_species` | `cd examples/chan2024_ni20cr_flinak/figures && python make_deep_plots.py` (writes `figures/deep/charge_parts.pdf` and `species_scale.pdf`; the file names in the paper differ) | `results/bvddft/chan2024/ni20cr/ni20cr_none*` |
| `fig_edl_charging_ions` | `python examples/chan2024_ni20cr_flinak/plot_charging_ions.py` | `results/bvddft/chan2024/edl_charging/` |
| `fig_edl_charging_3d` | `python examples/chan2024_ni20cr_flinak/edl_charging_map.py` (recompute) | none |
| `fig_md_interface` | `python examples/chan2024_ni20cr_flinak/md/plot_interface.py results/bvddft/chan2024/md/ni20cr_if fig_md_interface.pdf results/bvddft/chan2024/background/profiles_ddft_eps2.npz results/bvddft/chan2024/background/profiles_ddft_eps5.npz` | `results/bvddft/chan2024/md/ni20cr_if/`, `background/` |
| Table of charge balance (SI) | `python examples/chan2024_ni20cr_flinak/make_mass_balance_table.py` | `results/bvddft/chan2024/ni20cr/` |
| Table of sensitivity runs (SI) | `python examples/chan2024_ni20cr_flinak/ni20cr_sensitivity.py run` (recompute), then `collect`, then `make_si_sensitivity_table.py` | `results/bvddft/chan2024/ni20cr/` |
| Summary of the revision fits | `python examples/chan2024_ni20cr_flinak/summarize_revision3.py` | `results/bvddft/chan2024/revision3/` |

## Recompute the calculations

| step | command |
|---|---|
| double-layer (Frumkin) tables | `python examples/chan2024_ni20cr_flinak/inner_tables.py --eps 2` (options in the script header: closures, permittivity, complexes) |
| pure-Cr LSV fits | `python examples/chan2024_ni20cr_flinak/fit_pure_cr_lsv.py --closure ddft --eps 2` (the run lists are `run_revision3_purecr.sh` and `run_revision3_purecr_ms.sh`) |
| Ni20Cr fits and blind prediction | `python examples/chan2024_ni20cr_flinak/fit_ni20cr.py --closure none` (run list: `run_revision3_ni20cr.sh`) |
| blind validation of the polarization curve | `python examples/chan2024_ni20cr_flinak/validate_polarization.py` |
| identifiability of the pure-Cr fit | `python examples/chan2024_ni20cr_flinak/identifiability_pure_cr.py --mode profile` |

Each script starts with a docstring that states its inputs and outputs. The `*.sh` run lists set `PYTHON` and `PYTHONPATH` for a cluster; edit `PY` at their top for your interpreter.

## Molecular dynamics

`md/` holds the LAMMPS inputs (`in.mf_anneal` for the anneal-and-quench runs of the revision), the cell builders (`make_flinak_mfx.py`, `make_interface.py`) and the analysis (`analyze_mf.py`, `analyze_cr.py`, `analyze_interface.py`). The ReaxFF parameter file of Arkoub et al. (2024) belongs to its authors and is not distributed here; obtain it from them and place it in the run folder as `ffield_NiCr-FLiNaK.ff`. Trajectories are not stored; the saved analysis results are in `results/bvddft/chan2024/md/`.

## Digitized data

All experimental curves come from open-access papers (Chan et al. 2023, 2024, 2025; Doniger et al. 2022). `examples/chan2024_ni20cr_flinak/data/*/digitize_*.py` are the digitization scripts, and each folder's `PROVENANCE.md` states the figure, the axis calibration and the number of points.

## License

MIT (see `LICENSE`).
