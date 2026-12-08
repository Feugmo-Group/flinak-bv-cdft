#!/bin/bash
# Revision (JES referees): NiF2, CrF2 and CrF3 in FLiNaK, 2 metal ions in about 1207 atoms (0.16 mol/L), random start,
# anneal-quench (in.mf_anneal: 1200 K, ramp to 873.15 K, NVT 873.15 K production), two seeds each, all six at once,
# one CPU thread each (OPENMP build). On promax the shared GB10 is saturated by other jobs: KOKKOS CUDA gave
# 3 steps/s for 2412 atoms against 12 steps/s for 1206 atoms on one CPU thread (1 thread beat 3 threads), so the
# runs use the CPU build and the smaller cell. No SLURM: nohup.
#   bash run_revision_promax.sh            # all six;  NANNEAL / NRAMP / NPROD steps override the defaults
#   bash run_revision_promax.sh nif2_s1    # one run
# Output: results/bvddft/chan2024/md/revision/<run>/{log.lammps,anneal.lammpstrj,prod.lammpstrj,*.restart,pid}
set -euo pipefail
MD=$(cd "$(dirname "$0")" && pwd)
OUT=$MD/../../../results/bvddft/chan2024/md/revision
LMP=$HOME/lammps-reaxff/omp/bin/lmp
NANNEAL=${NANNEAL:-240000}
NRAMP=${NRAMP:-60000}
NPROD=${NPROD:-600000}
declare -A ARGS=(
  [nif2_s1]="--metal Ni --x 2 --seed 31" [nif2_s2]="--metal Ni --x 2 --seed 32"
  [crf2_s1]="--metal Cr --x 2 --seed 41" [crf2_s2]="--metal Cr --x 2 --seed 42"
  [crf3_s1]="--metal Cr --x 3 --seed 51" [crf3_s2]="--metal Cr --x 3 --seed 52" )
RUNS=${*:-nif2_s1 nif2_s2 crf2_s1 crf2_s2 crf3_s1 crf3_s2}
i=0
for r in $RUNS; do
  i=$((i+1))
  mkdir -p "$OUT/$r"; cd "$OUT/$r"
  [ -f cell.data ] || python3 "$MD/make_flinak_mfx.py" ${ARGS[$r]} --pairs 600 --nm 2 --out cell.data > build.txt
  ln -sf "$MD/ffield_NiCr-FLiNaK.ff" .
  cp "$MD/in.mf_anneal" .
  seed=$(( 8800 + $(echo ${ARGS[$r]} | awk '{print $NF}') ))
  OMP_NUM_THREADS=1 nohup "$LMP" -sf omp -pk omp 1 \
      -var data cell.data -var vseed $seed -var nanneal $NANNEAL -var nramp $NRAMP -var nprod $NPROD \
      -in in.mf_anneal -log log.lammps > stdout.txt 2>&1 &
  echo $! > pid
  echo "$r pid $(cat pid) seed $seed $(cat build.txt)"
done
