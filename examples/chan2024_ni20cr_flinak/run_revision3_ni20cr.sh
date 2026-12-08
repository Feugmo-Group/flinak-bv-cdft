#!/bin/bash
# Three-referee revision: Ni20Cr reduced-model scans (consistent rate law, E_pzc scan, multi-start in k_Ni)
# and the referee-1 tests (measured NiF2 solubility, Ni kinetics from pure Ni, cathodic current at +1.75 V).
#   nohup bash examples/chan2024_ni20cr_flinak/run_revision3_ni20cr.sh > results/bvddft/chan2024/revision3/ni20cr.log 2>&1 &
PY=${PYTHON:-$HOME/Code/python/fluidax/.venv/bin/python}
export PYTHONPATH=src OMP_NUM_THREADS=1
OUT=results/bvddft/chan2024/revision3/ni20cr; mkdir -p $OUT
S=examples/chan2024_ni20cr_flinak/fit_ni20cr.py
J="--no-full --out $OUT"
{
for c in "none" "none --csat 2e-5" "none --ni-from-pure" "none --cathodic" "none --ni-from-pure --csat 2e-5" "none --csat 2e-5 --cathodic"; do
  echo "--closure $c $J"; done
for e in 0.6 0.8 1.0 1.1 1.2 1.4 1.6 1.8; do
  for sp in "--closure ddft --eps 2" "--closure ddft --eps 5" "--closure pb --eps 2" \
            "--closure ddft --eps 2 --complex --ligand" "--closure ddft --eps 5 --complex --ligand"; do
    for k in -8 -12 -16 -20 -24; do
      echo "$sp --epzc $e --form frumkin --x0 log10_kNi=$k --tag-suffix _k$k $J"; done; done
  echo "--closure ddft --eps 2 --epzc $e $J"
  echo "--closure ddft --eps 2 --complex --epzc $e $J"
done
} > $OUT/jobs.txt
cat $OUT/jobs.txt | xargs -P 3 -I{} sh -c "$PY $S {} > /dev/null 2>&1"
echo ALL DONE
