#!/bin/bash
# Hardened Cr speciation runs on yemba_local (one A30 each). Array tasks:
#   1,2: 624 atoms, octahedral [CrF6] start, 1 ns;  3,4: 624 atoms, random start, 1 ns (new seeds)
#   5: 2412 atoms (3 Cr, about 0.12 M), octahedral start, 500 ps;  6: same cell, random start, 500 ps
# Inputs in the submit directory: ffield_NiCr-FLiNaK.ff, in.cr_long, oct_s1/2.data, rnd_s1/2.data, dil_oct.data, dil_rnd.data
#SBATCH -J cr_long
#SBATCH -t 48:00:00
#SBATCH -c 2
#SBATCH --gres=gpu:1
#SBATCH -o slurm_long_%a.out
#SBATCH --array=1-6
source /usr/local/Modules/init/bash
module load oneapi >/dev/null 2>&1
export LD_LIBRARY_PATH=/usr/local/mpi/openmpi4.1.2/gcc/11.3.1/lib:/opt/nvidia/hpc_sdk/Linux_x86_64/25.3/cuda/12.8/lib64:$LD_LIBRARY_PATH
export PATH=/usr/local/mpi/openmpi4.1.2/gcc/11.3.1/bin:$PATH
i=$SLURM_ARRAY_TASK_ID
case $i in
  1) d=oct1; data=oct_s1.data; n=4000000 ;;
  2) d=oct2; data=oct_s2.data; n=4000000 ;;
  3) d=rnd1; data=rnd_s1.data; n=4000000 ;;
  4) d=rnd2; data=rnd_s2.data; n=4000000 ;;
  5) d=dil_oct; data=dil_oct.data; n=2000000 ;;
  6) d=dil_rnd; data=dil_rnd.data; n=2000000 ;;
esac
mkdir -p long_$d && cd long_$d && cp ../ffield_NiCr-FLiNaK.ff ../in.cr_long .
$HOME/lammps-reaxff-kokkos/bin/lmp -k on g 1 -sf kk -pk kokkos newton on neigh half -var data ../$data -var vseed $((9500+i)) -var nsteps $n -in in.cr_long -log log.lammps
