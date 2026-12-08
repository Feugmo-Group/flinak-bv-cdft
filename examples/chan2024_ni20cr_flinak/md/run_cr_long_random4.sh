#!/bin/bash
# Second referee report, major 4 (laptop draft, not submitted; job 1689 from run_cr_long.sh covers the octahedral and dilute cells): the four existing random-start 624-atom cells (flinak_cr_s1..4.data) extended to 1 ns, new velocity seeds.
# Submit from the directory that holds the data files, ffield_NiCr-FLiNaK.ff and in.cr_spec_gpu:  sbatch run_cr_long_random4.sh
#SBATCH -J cr_long_rnd4
#SBATCH -t 16:00:00
#SBATCH -c 2
#SBATCH --gres=gpu:1
#SBATCH -o slurm_long_s%a.out
#SBATCH --array=1-4
source /usr/local/Modules/init/bash
module load oneapi >/dev/null 2>&1
export LD_LIBRARY_PATH=/usr/local/mpi/openmpi4.1.2/gcc/11.3.1/lib:/opt/nvidia/hpc_sdk/Linux_x86_64/25.3/cuda/12.8/lib64:$LD_LIBRARY_PATH
export PATH=/usr/local/mpi/openmpi4.1.2/gcc/11.3.1/bin:$PATH
s=$SLURM_ARRAY_TASK_ID
mkdir -p long_s$s && cd long_s$s && cp ../ffield_NiCr-FLiNaK.ff ../in.cr_spec_gpu .
$HOME/lammps-reaxff-kokkos/bin/lmp -k on g 1 -sf kk -pk kokkos newton on neigh half -var data ../flinak_cr_s$s.data -var vseed $((7300+s)) -var nsteps 4000000 -in in.cr_spec_gpu -log log.lammps
python ../analyze_cr.py prod.lammpstrj --skip-ps 25 --block-ps 50 --out cr_speciation.json
