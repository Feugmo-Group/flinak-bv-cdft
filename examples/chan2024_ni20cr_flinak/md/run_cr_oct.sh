#!/bin/bash
# Second referee report, major 4: Cr speciation from an octahedral [CrF6] start, 1 ns, four seeds (same 624-atom cell as run.sh).
# 200 ps of the 624-atom cell took 4860 s on one GPU, so 1 ns takes about 7 h.
# Submit from the directory that holds ffield_NiCr-FLiNaK.ff, in.cr_spec_gpu and make_flinak_cr.py:  sbatch run_cr_oct.sh
#SBATCH -J cr_oct
#SBATCH -t 16:00:00
#SBATCH -c 2
#SBATCH --gres=gpu:1
#SBATCH -o slurm_oct_s%a.out
#SBATCH --array=1-4
source /usr/local/Modules/init/bash
module load oneapi >/dev/null 2>&1
export LD_LIBRARY_PATH=/usr/local/mpi/openmpi4.1.2/gcc/11.3.1/lib:/opt/nvidia/hpc_sdk/Linux_x86_64/25.3/cuda/12.8/lib64:$LD_LIBRARY_PATH
export PATH=/usr/local/mpi/openmpi4.1.2/gcc/11.3.1/bin:$PATH
s=$SLURM_ARRAY_TASK_ID
[ -f flinak_cr_oct_s$s.data ] || python make_flinak_cr.py --pairs 300 --ncr 6 --init octahedral --seed $((10+s)) --out flinak_cr_oct_s$s.data
mkdir -p oct_s$s && cd oct_s$s && cp ../ffield_NiCr-FLiNaK.ff ../in.cr_spec_gpu .
$HOME/lammps-reaxff-kokkos/bin/lmp -k on g 1 -sf kk -pk kokkos newton on neigh half -var data ../flinak_cr_oct_s$s.data -var vseed $((7100+s)) -var nsteps 4000000 -in in.cr_spec_gpu -log log.lammps
python ../analyze_cr.py prod.lammpstrj --skip-ps 25 --block-ps 50 --out cr_speciation.json
