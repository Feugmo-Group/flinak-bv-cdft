# AIMD check of the Cr(III) species in FLiNaK (CP2K, Rorqual)

Question: is the coordination of Cr(III) in FLiNaK 4, 5 or 6 (octahedral `[CrF6]3-`)? The ReaxFF runs did not settle it
(the coordination stays where it starts, no ligand exchange in 1 ns). This is the check named in the review: ab initio MD.

Setup (as in `../../../../alchemi`, FLiNaK AIMD): r2SCAN + rVV10, 600 Ry, DZVP-MOLOPT-SCAN, UZH potentials,
CSVR thermostat, 0.5 fs. Differences: spin-polarized (UKS, multiplicity 4, quartet d3 Cr(III)) and NVT at the
experimental density (2.034 g/cm3) in a cubic 13.967 A cell.

| run | start | atoms |
|---|---|---|
| `run_random/` | CrF3 placed at random in FLiNaK | 160 (1 Cr, 81 F, 36 Li, 9 Na, 33 K) |
| `run_oct/` | `[CrF6]` octahedron (Cr-F 1.95 A) | 160, same composition |

Cr content 0.61 mol/L, about 12 times the K3CrF6 solubility (0.05 mol/L); a dilute cell is out of reach of AIMD.
12 ps (24000 steps), the first 3 ps discarded. One Cr per cell gives one coordination sample per frame; the two starts
test whether the result depends on the starting point as the ReaxFF runs did.

## Run on Rorqual

Rorqual needs multi-factor authentication, so the job cannot be submitted non-interactively. Open a master connection once
(ControlPersist keeps it for 24 h, see `~/.ssh/config`) and then everything below can be scripted:

    ssh rorqual            # approve the MFA prompt, then leave it open or exit; the control socket stays

    # 1. check the module exists (Rorqual has 2023.1 and 2025.2; the alchemi runs used 2025.1 elsewhere; the binary is cp2k.psmp)
    ssh rorqual 'module spider cp2k'
    # 2. copy and submit
    rsync -a run_random run_oct rorqual:scratch/crf3_flinak/
    ssh rorqual 'cd scratch/crf3_flinak/run_random && sbatch submit_cp2k.sh; cd ../run_oct && sbatch submit_cp2k.sh'
    # 3. continue after the 7-day limit: submit again (the script adds an EXT_RESTART block when a restart file exists)

Each job uses 96 MPI tasks. The throughput of 165 atoms was about 10000 steps in 5 days on 32 tasks in the alchemi runs;
check `traj.out` after an hour and change `--ntasks` if needed.

## Analysis

    python analyze_aimd.py run_oct/FLiNaKCr-pos-1.xyz 13.9672 --dt-fs 1.0 --skip-ps 3 --out run_oct/cr_aimd.json

gives the coordination number against time, mean Cr-F distance and the complex diameter to compare with the ReaxFF
values (coordination 4-6 by start, d = 0.207-0.209 nm, sigma = 0.68 nm).
Submitted 2026-11-06 (first attempt, cancelled 2026-11-07): random start overheated to 4000 K within 16 fs and the 96 tasks
were spread over 26 nodes (1440 s per MD step). The runs now start with a 120-step geometry optimisation, one node of 96 tasks each.
Resubmitted 2026-11-07 on Rorqual: random 25937015, octahedral 25937016 (~/scratch/crf3_flinak/run_*).
