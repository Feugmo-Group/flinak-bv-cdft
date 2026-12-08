"""Write the CP2K AIMD inputs (r2SCAN + rVV10, spin-polarized Cr(III)) for the two starts: random and octahedral.

  python make_inputs.py          # creates run_random/ and run_oct/ with run.inp, the start xyz and submit_cp2k.sh

Setup follows the FLiNaK AIMD of ../../../alchemi (r2SCAN-rVV10, 600 Ry, DZVP-MOLOPT-SCAN, UZH potentials), with two
changes that the single Cr(III) needs: spin-polarized (UKS, quartet d3 ion) and NVT at the fixed ReaxFF density cell.
"""

import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
T = 873.15
STEPS = 24000          # 12 ps at 0.5 fs; the first 3 ps are equilibration

TEMPLATE = """@SET SYSTEM FLiNaKCr
&GLOBAL
  PROJECT FLiNaKCr
  RUN_TYPE MD
  WALLTIME 587000
  IOLEVEL LOW
&END GLOBAL

&FORCE_EVAL
  METHOD Quickstep
  &DFT
    BASIS_SET_FILE_NAME BASIS_MOLOPT_UZH
    POTENTIAL_FILE_NAME POTENTIAL_UZH
    UKS TRUE
    CHARGE 0
    MULTIPLICITY 4
    &MGRID
      CUTOFF [Ry] 600
    &END MGRID
    &QS
      METHOD GPW
      EPS_DEFAULT 1.0E-10
      EXTRAPOLATION ASPC
      EXTRAPOLATION_ORDER 3
    &END QS
    &POISSON
      PERIODIC XYZ
    &END POISSON
    &SCF
      SCF_GUESS ATOMIC
      MAX_SCF 50
      EPS_SCF 1.0E-6
      &OT
        PRECONDITIONER FULL_SINGLE_INVERSE
        MINIMIZER CG
      &END OT
      &OUTER_SCF
        MAX_SCF 50
        EPS_SCF 1.0E-6
      &END OUTER_SCF
      &PRINT
        &RESTART OFF
        &END RESTART
      &END PRINT
    &END SCF
    &XC
      &XC_GRID
        XC_SMOOTH_RHO NN4
        XC_DERIV NN4_SMOOTH
      &END XC_GRID
      &XC_FUNCTIONAL
        &MGGA_X_R2SCAN
        &END MGGA_X_R2SCAN
        &MGGA_C_R2SCAN
        &END MGGA_C_R2SCAN
      &END XC_FUNCTIONAL
      &VDW_POTENTIAL
        POTENTIAL_TYPE NON_LOCAL
        &NON_LOCAL
          CUTOFF [Ry] 300
          KERNEL_FILE_NAME rVV10_kernel_table.dat
          PARAMETERS 6.3 0.0093
          SCALE 1.0
          TYPE RVV10
        &END NON_LOCAL
      &END VDW_POTENTIAL
    &END XC
    &PRINT
      &HIRSHFELD
        FILENAME =${SYSTEM}.charges
        &EACH
          MD 10
        &END EACH
      &END HIRSHFELD
    &END PRINT
  &END DFT
  &SUBSYS
    &CELL
      ABC [angstrom] @L@ @L@ @L@
    &END CELL
    &TOPOLOGY
      COORD_FILE_NAME @XYZ@
      COORD_FILE_FORMAT XYZ
    &END TOPOLOGY
    &KIND F
      BASIS_SET DZVP-MOLOPT-SCAN-GTH-q7
      POTENTIAL GTH-SCAN-q7
    &END KIND
    &KIND K
      BASIS_SET DZVP-MOLOPT-SCAN-GTH-q9
      POTENTIAL GTH-SCAN-q9
    &END KIND
    &KIND Li
      BASIS_SET DZVP-MOLOPT-SCAN-GTH-q3
      POTENTIAL GTH-SCAN-q3
    &END KIND
    &KIND Na
      BASIS_SET DZVP-MOLOPT-SCAN-GTH-q9
      POTENTIAL GTH-SCAN-q9
    &END KIND
    &KIND Cr
      BASIS_SET DZVP-MOLOPT-SCAN-GTH-q14
      POTENTIAL GTH-SCAN-q14
    &END KIND
  &END SUBSYS
&END FORCE_EVAL

&MOTION
  &MD
    ENSEMBLE NVT
    STEPS @STEPS@
    TIMESTEP 0.5
    TEMPERATURE @T@
    &THERMOSTAT
      REGION GLOBAL
      TYPE CSVR
      &CSVR
        TIMECON 50
      &END CSVR
    &END THERMOSTAT
  &END MD
  &PRINT
    &TRAJECTORY
      FILENAME =${SYSTEM}-pos.xyz
      &EACH
        MD 2
      &END EACH
    &END TRAJECTORY
    &RESTART
      &EACH
        MD 50
      &END EACH
      BACKUP_COPIES 1
    &END RESTART
  &END PRINT
&END MOTION
"""

def opt_input(md):
    """Same DFT settings, RUN_TYPE GEO_OPT (BFGS, 120 steps) to remove the overlaps of the random start before the MD."""
    s = md.replace("PROJECT FLiNaKCr", "PROJECT FLiNaKCrOpt").replace("RUN_TYPE MD", "RUN_TYPE GEO_OPT")
    s = s.replace("@SET SYSTEM FLiNaKCr", "@SET SYSTEM FLiNaKCrOpt")
    i = s.index("&MOTION")
    return s[:i] + "&MOTION\n  &GEO_OPT\n    TYPE MINIMIZATION\n    OPTIMIZER BFGS\n    MAX_ITER 120\n    MAX_FORCE 2.0E-3\n  &END GEO_OPT\n&END MOTION\n"


SUBMIT = """#!/bin/bash
#SBATCH --account=def-ctetsass
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=96
#SBATCH --mem-per-cpu=3000M
#SBATCH --time=07-00:00:00
#SBATCH --job-name=@NAME@
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err

module load StdEnv/2023 gcc/12.3 openmpi/4.1.5 cp2k/2025.2
export OMP_NUM_THREADS=1

# Stage 1: geometry optimisation of the start (skipped once its output exists)
if [ ! -f start_md.xyz ]; then
  srun cp2k.psmp -i opt.inp -o opt.out
  python3 - <<'PY'
L = open("FLiNaKCrOpt-pos-1.xyz").read().splitlines()
n = int(L[0])
open("start_md.xyz", "w").write(chr(10).join(L[-(n + 2):]) + chr(10))
PY
fi

# Restart: run.inp starts from the xyz; when a restart file exists the run continues from it.
if [ -f FLiNaKCr-1.restart ]; then
  python3 - <<'PY'
import re
s = open("run.inp").read()
if "&EXT_RESTART" not in s:
    s += "\\n&EXT_RESTART\\n  RESTART_FILE_NAME FLiNaKCr-1.restart\\n  RESTART_POS TRUE\\n  RESTART_VEL TRUE\\n  RESTART_THERMOSTAT TRUE\\n&END EXT_RESTART\\n"
    open("run.inp", "w").write(s)
PY
fi
srun cp2k.psmp -i run.inp -o traj.out
"""


def main():
    for tag, src in (("random", "cr_random"), ("oct", "cr_oct")):
        d = HERE / f"run_{tag}"
        d.mkdir(exist_ok=True)
        shutil.copy(HERE / f"{src}.xyz", d / f"start_{tag}.xyz")
        L = re.search(r"L = ([0-9.]+)", (HERE / f"{src}.xyz").read_text().splitlines()[1]).group(1)
        s = TEMPLATE.replace("@L@", L).replace("@XYZ@", f"start_{tag}.xyz").replace("@STEPS@", str(STEPS)).replace("@T@", f"{T}")
        (d / "run.inp").write_text(s.replace(f"start_{tag}.xyz", "start_md.xyz"))
        (d / "opt.inp").write_text(opt_input(s))
        (d / "submit_cp2k.sh").write_text(SUBMIT.replace("@NAME@", f"CrF3_FLiNaK_{tag}"))
        print(d)


if __name__ == "__main__":
    main()
