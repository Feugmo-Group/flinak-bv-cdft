#!/bin/bash
# Four Ni20Cr|FLiNaK ReaxFF runs on yemba_local (one A30 each): array 1,2 = 873.15 K seeds 1,2; 3,4 = 1073.15 K seeds 1,2.
# Needs ffield_NiCr-FLiNaK.ff, in.interface and interface_s{1,2}.data in the submit directory.
#SBATCH -J ni20cr_if
#SBATCH -t 12:00:00
#SBATCH -c 2
#SBATCH --gres=gpu:1
#SBATCH -o slurm_%a.out
#SBATCH --array=1-4
source /usr/local/Modules/init/bash
module load oneapi >/dev/null 2>&1
export LD_LIBRARY_PATH=/usr/local/mpi/openmpi4.1.2/gcc/11.3.1/lib:/opt/nvidia/hpc_sdk/Linux_x86_64/25.3/cuda/12.8/lib64:$LD_LIBRARY_PATH
export PATH=/usr/local/mpi/openmpi4.1.2/gcc/11.3.1/bin:$PATH
i=$SLURM_ARRAY_TASK_ID
seed=$(( (i - 1) % 2 + 1 ))
if [ $i -le 2 ]; then T=873.15; tag=T873; else T=1073.15; tag=T1073; fi
d=${tag}_s$seed
mkdir -p $d && cd $d && cp ../ffield_NiCr-FLiNaK.ff ../in.interface .
$HOME/lammps-reaxff-kokkos/bin/lmp -k on g 1 -sf kk -pk kokkos newton on neigh half -var data ../interface_s$seed.data -var vseed $((8000+i)) -var T $T -in in.interface -log log.lammps
