#!/bin/bash
# Analyse the revision runs (run_revision_promax.sh) as far as they have got: the 1200 K anneal (CN against time,
# fixed cutoff) and the 873.15 K production (first 25 ps discarded), then pool the two seeds of each system.
#   bash analyze_revision.sh > revision_tables.md
MD=$(cd "$(dirname "$0")" && pwd)
OUT=$MD/../../../results/bvddft/chan2024/md/revision
cd "$OUT"
for r in nif2_s1 nif2_s2 crf2_s1 crf2_s2 crf3_s1 crf3_s2; do
  c=Cr; [ "${r:0:2}" = ni ] && c=Ni
  [ -s $r/anneal.lammpstrj ] && python3 "$MD/analyze_mf.py" $r/anneal.lammpstrj --center $c --skip-ps 0 --block-ps 10 --tmax-ps 10 --out $r/anneal.json > /dev/null
  [ -s $r/prod.lammpstrj ] && python3 "$MD/analyze_mf.py" $r/prod.lammpstrj --center $c --skip-ps 25 --block-ps 25 --tmax-ps 20 --out $r/prod.json > /dev/null
done
for s in nif2:NiF2 crf2:CrF2 crf3:CrF3; do
  echo; echo "### ${s#*:} anneal 1200 K"; python3 "$MD/summarize_mf.py" --label "${s#*:} 1200 K" ${s%:*}_s*/anneal.json 2>/dev/null
  echo; echo "### ${s#*:} 873 K production"; python3 "$MD/summarize_mf.py" --label "${s#*:} 873 K" ${s%:*}_s*/prod.json 2>/dev/null
done
