#!/bin/bash
# Second referee report, major 4: one Cr in a 3304-atom cell (0.03 mol/L, below the K3CrF6 solubility of 0.05 mol/L), 500 ps, four seeds.
# The cost scales with the atom count: about 5.3 times the 624-atom cell, so roughly 18 h for 500 ps. Random start, as run.sh.
# Submit from the directory that holds ffield_NiCr-FLiNaK.ff, in.cr_spec_gpu and make_flinak_cr.py:  sbatch run_cr_dilute.sh
#SBATCH -J cr_dilute
#SBATCH -t 30:00:00
#SBATCH -c 2
#SBATCH --gres=gpu:1
#SBATCH -o slurm_dilute_s%a.out
#SBATCH --array=1-4
source /usr/local/Modules/init/bash
module load oneapi >/dev/null 2>&1
export LD_LIBRARY_PATH=/usr/local/mpi/openmpi4.1.2/gcc/11.3.1/lib:/opt/nvidia/hpc_sdk/Linux_x86_64/25.3/cuda/12.8/lib64:$LD_LIBRARY_PATH
export PATH=/usr/local/mpi/openmpi4.1.2/gcc/11.3.1/bin:$PATH
s=$SLURM_ARRAY_TASK_ID
[ -f flinak_cr_dilute_s$s.data ] || python make_flinak_cr.py --pairs 1650 --ncr 1 --seed $((20+s)) --out flinak_cr_dilute_s$s.data
mkdir -p dilute_s$s && cd dilute_s$s && cp ../ffield_NiCr-FLiNaK.ff ../in.cr_spec_gpu .
$HOME/lammps-reaxff-kokkos/bin/lmp -k on g 1 -sf kk -pk kokkos newton on neigh half -var data ../flinak_cr_dilute_s$s.data -var vseed $((7200+s)) -var nsteps 2000000 -in in.cr_spec_gpu -log log.lammps
python ../analyze_cr.py prod.lammpstrj --skip-ps 25 --block-ps 50 --out cr_speciation.json
