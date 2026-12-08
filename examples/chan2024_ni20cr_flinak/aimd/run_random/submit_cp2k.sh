#!/bin/bash
#SBATCH --account=def-ctetsass
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=96
#SBATCH --mem-per-cpu=3000M
#SBATCH --time=07-00:00:00
#SBATCH --job-name=CrF3_FLiNaK_random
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
    s += "\n&EXT_RESTART\n  RESTART_FILE_NAME FLiNaKCr-1.restart\n  RESTART_POS TRUE\n  RESTART_VEL TRUE\n  RESTART_THERMOSTAT TRUE\n&END EXT_RESTART\n"
    open("run.inp", "w").write(s)
PY
fi
srun cp2k.psmp -i run.inp -o traj.out
