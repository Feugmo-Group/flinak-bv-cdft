#!/bin/bash
# Four 250 ps Ni20Cr|FLiNaK runs at 873.15 K, seeds 3-6 (array 1-4), the 873 K counterpart of run_interface_long.sh (second referee report: error bars need more runs).
#SBATCH -J ni20cr_ifL873
#SBATCH -t 24:00:00
#SBATCH -c 2
#SBATCH --gres=gpu:1
#SBATCH -o slurmL873_%a.out
#SBATCH --array=1-4
source /usr/local/Modules/init/bash
module load oneapi >/dev/null 2>&1
export LD_LIBRARY_PATH=/usr/local/mpi/openmpi4.1.2/gcc/11.3.1/lib:/opt/nvidia/hpc_sdk/Linux_x86_64/25.3/cuda/12.8/lib64:$LD_LIBRARY_PATH
export PATH=/usr/local/mpi/openmpi4.1.2/gcc/11.3.1/bin:$PATH
i=$SLURM_ARRAY_TASK_ID
seed=$((i + 2))
d=L873_s$seed
mkdir -p $d && cd $d && cp ../ffield_NiCr-FLiNaK.ff . && cp ../in.interface_long in.interface
$HOME/lammps-reaxff-kokkos/bin/lmp -k on g 1 -sf kk -pk kokkos newton on neigh half -var data ../interface_s$seed.data -var vseed $((9000+i)) -var T 873.15 -in in.interface -log log.lammps
