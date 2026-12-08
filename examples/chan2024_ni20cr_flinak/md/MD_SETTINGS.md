# ReaxFF MD settings for the Cr speciation runs (SI table)

Taken from the inputs in this folder (`in.cr_speciation`, `in.cr_spec_gpu`, `in.cr_long`, revision: `in.mf_anneal`),
the cell builders (`make_flinak_cr.py`, `make_flinak_mfx.py`), the analysis (`analyze_cr.py`, `analyze_mf.py`) and the
LAMMPS logs in `results/bvddft/chan2024/md/{cr_spec,cr_gpu,cr_long}/`. Thermo averages are over the logs after 25 ps.

| Setting | Value |
|---|---|
| Code | LAMMPS 22 Jul 2025 (stable), KOKKOS 4.6.2 on one NVIDIA A30 per run (`pair reaxff/kk`, `fix qeq/reaxff/kk`); cross-check run on CPU without KOKKOS (`cr_spec`). Revision runs: LAMMPS 30 Sep 2026 (stable, Update 1), OPENMP package on one CPU thread per run (pair reaxff/omp, fix qeq/reaxff/omp; ARM Grace CPU of an NVIDIA DGX Spark) |
| Force field | ReaxFF NiCr/FLiNaK of Arkoub et al. (2024), element order Cr Ni F Li Na K; `pair_style reaxff NULL safezone 3.0 mincap 200` (default ReaxFF control: nonbonded cutoff 10 A, bond-order cutoff 0.1, H-bond cutoff 7.5 A) |
| Charges | `fix qeq/reaxff 1 0.0 10.0 1e-6 reaxff`: QEq every step, taper 0 to 10 A, convergence tolerance 1e-6, chi/eta/gamma from the ReaxFF file |
| Units, timestep | `real`; 0.25 fs |
| Ensemble | NVT, volume fixed at the experimental FLiNaK density at 873 K, 2.0342 g/cm3 (Williams et al. 2006); no NPT |
| Thermostat | Nose-Hoover chain (LAMMPS `fix nvt`, chain length 3 by default), T = 873.15 K, damping time 25 fs (100 steps) |
| Thermostat check | <T> = 873.2 K, rms fluctuation 28 K (624 atoms) and 15 K (2412 atoms) |
| Pressure at fixed density (check) | -56 +- 1160 atm (2412 atoms), 1400 +- 3100 atm (624 atoms, 6 Cr); mean and rms over the run. The dilute cell is at about zero pressure at the experimental density |
| Neighbor list | skin 2.0 A, rebuilt when needed, checked every step |
| Start | Atoms placed at random with a minimum separation of 1.7 A (`--init octahedral`: each Cr as a [CrF6] octahedron, Cr-F 1.90 A); conjugate-gradient minimisation (etol 1e-6, ftol 1e-8, at most 2000 iterations); Gaussian velocities at 873.15 K, independent seed per run |
| Revision anneal-quench (`in.mf_anneal`) | after minimisation: NVT 1200 K for 60 ps, linear ramp 1200 to 873.15 K over 15 ps (same thermostat), then NVT 873.15 K production of 150 ps (lengths set by the available CPU time, 0.26 ns/day per run); volume kept at the 873 K density |
| Equilibration discarded | first 25 ps of every 873 K run (`--skip-ps 25`); for the anneal-quench runs the 873 K production starts after the ramp and its first 25 ps are also discarded |
| Sampling | one frame every 400 steps (0.1 ps), positions and charges |
| Cr-F (Ni-F) coordination cutoff | first minimum of the M-F radial distribution function of each run (search between the peak and 4 A, 0.02 A bins): 2.27 to 2.39 A for Cr-F; the paper quotes 0.232(2) nm over the four 200 ps replicas |
| Complex size | sigma = 2 (d_MF + r_F), d_MF the mean M-F distance inside the cutoff, r_F = 0.133 nm (Shannon F-) |
| Bridging fraction | number of F inside the cutoff of two or more metal ions divided by the number of F inside the cutoff of at least one metal ion, per frame, averaged |
| Ligand exchange | continuous and intermittent first-shell residence functions C(t) (to 20 ps in the original analysis, 50 ps in `analyze_mf.py`); exchange events counted with 0.3 A hysteresis (a bound F leaves when r > rcut + 0.3 A) |
| Error estimate | 200 ps replicas: standard error over 4 independent replicas. Long runs and revision runs: coordination in blocks of 25 ps (`analyze_cr.py`) or 50 ps (`analyze_mf.py`), standard error of the block means; because the first shell does not exchange on the run time scale, the block error underestimates the uncertainty and the spread between independent starts is the honest error |
| Van der Waals warning | LAMMPS reports that the file gives Li and K inner-wall+shielding vdW and keeps the setting of the earlier elements for all pairs (see Methods) |

## Cells

| Cell | Composition | Atoms | Box (A) | Metal content | Runs |
|---|---|---|---|---|---|
| Concentrated | 140 LiF, 34 NaF, 126 KF + 6 CrF3 | 624 | 21.994 | 6 Cr per cell, 0.94 mol/L | 4 x 200 ps random (`cr_gpu`), 1 x 100 ps CPU (`cr_spec`), 2 x 1 ns random, 2 x 1 ns octahedral (`cr_long`) |
| Dilute | 558 LiF, 138 NaF, 504 KF + 3 CrF3 | 2412 | 34.402 | 3 Cr per cell, 0.122 mol/L | 0.5 ns random, 0.5 ns octahedral (`cr_long/long_dil_*`) |
| Revision NiF2 | 279 LiF, 69 NaF, 252 KF + 2 NiF2 | 1206 | 27.32 | 2 Ni per cell, 0.163 mol/L | 2 seeds, anneal-quench, see REVISION_MD_RESULTS.md |
| Revision CrF2 | 279 LiF, 69 NaF, 252 KF + 2 CrF2 | 1206 | 27.31 | 2 Cr per cell, 0.163 mol/L | 2 seeds, anneal-quench |
| Revision CrF3 | 279 LiF, 69 NaF, 252 KF + 2 CrF3 | 1208 | 27.32 | 2 Cr per cell, 0.163 mol/L | 2 seeds, anneal-quench |

The oxidation state of the solute enters only through the stoichiometry (2 or 3 F per metal, so that the cell is
neutral); ReaxFF/QEq does not fix ionic charges, and the metal partial charge (about +0.42 e for Cr in CrF3 cells)
is not an oxidation state.
