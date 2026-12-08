#!/bin/bash
# Multi-start of the pure-Cr fits that stalled from the concentration-form optimum (eps = 2 cDFT, FMT complexes):
# shifted k1 and E_pzc starts. nohup bash examples/chan2024_ni20cr_flinak/run_revision3_purecr_ms.sh > results/bvddft/chan2024/revision3/purecr_ms.log 2>&1 &
PY=${PYTHON:-$HOME/Code/python/fluidax/.venv/bin/python}
export PYTHONPATH=src OMP_NUM_THREADS=1
OUT=results/bvddft/chan2024/revision3/pure_cr; S=examples/chan2024_ni20cr_flinak/fit_pure_cr_lsv.py
G=results/bvddft/chan2024/pure_cr_lsv/fit_ddft_eps2_contact_complex_lumped3_concentration_good.json
{
for sp in "--closure ddft --eps 2" "--closure ddft --eps 2 --complex --ligand" "--closure fmt --eps 2 --complex --ligand"; do
  for k in -10 -13 -16; do for e in 0.6 1.0 1.4; do
    echo "$sp --form frumkin --x0-from $G --x0 log10_k1=$k,E_pzc=$e --tag-suffix _ms_k${k}_e${e} --maxiter 80 --out $OUT"
  done; done; done
} > $OUT/jobs_ms.txt
cat $OUT/jobs_ms.txt | xargs -P ${NP:-6} -I{} sh -c "$PY $S {} > /dev/null 2>&1"
echo ALL DONE
