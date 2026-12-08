#!/bin/bash
# Three-referee revision: pure-Cr fits with the consistent (frumkin) rate law, n = 2 test, fixed cathodic
# limit and uncertainty of the no-double-layer fit. Run from the repository root on promax:
#   nohup bash examples/chan2024_ni20cr_flinak/run_revision3_purecr.sh > results/bvddft/chan2024/revision3/purecr.log 2>&1 &
PY=${PYTHON:-$HOME/Code/python/fluidax/.venv/bin/python}
export PYTHONPATH=src OMP_NUM_THREADS=1 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
OUT=results/bvddft/chan2024/revision3/pure_cr; mkdir -p $OUT
S=examples/chan2024_ni20cr_flinak/fit_pure_cr_lsv.py
G=results/bvddft/chan2024/pure_cr_lsv/fit_ddft_eps2_contact_complex_lumped3_concentration_good.json
N=results/bvddft/chan2024/pure_cr_lsv/fit_none_lumped3_concentration_fitRs_fromA.json
J="--maxiter 80 --out $OUT"
cat > $OUT/jobs.txt <<JOBS
--closure pb --eps 2 --form frumkin --x0-from $G $J
--closure fmt --eps 2 --form frumkin --x0-from $G $J
--closure ddft --eps 2 --form frumkin --x0-from $G $J
--closure ddft --eps 5 --form frumkin --x0-from $G $J
--closure ddft --eps 2 --form frumkin --fix-epzc 1.1 --x0-from $G $J
--closure ddft --eps 5 --form frumkin --fix-epzc 1.1 --x0-from $G $J
--closure pb --eps 2 --complex --ligand --form frumkin --x0-from $G $J
--closure fmt --eps 2 --complex --ligand --form frumkin --x0-from $G $J
--closure fmt --eps 5 --complex --ligand --form frumkin --x0-from $G $J
--closure ddft --eps 2 --complex --ligand --form frumkin --x0-from $G $J
--closure ddft --eps 5 --complex --ligand --form frumkin --x0-from $G $J
--closure ddft --eps 2 --complex --ligand --form frumkin --no-ts --x0-from $G $J
--closure ddft --eps 5 --complex --ligand --form frumkin --no-ts --x0-from $G $J
--closure none --x0-from $N $J --tag-suffix _unc
--closure none --mech lumped2 $J
--closure none --mech lumped2 --fit-rs $J
--closure none --ilim 1.0 --x0-from $N $J
JOBS
cat $OUT/jobs.txt | xargs -P 5 -I{} sh -c "$PY $S {} 2>&1 | grep -v Warning" 
echo ALL DONE
