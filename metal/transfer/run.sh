#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
d=data-local/experiments
b=${1:-$d/oa-o1}
py=${2:-$d/iso-v1/env/bin/python}
n=${3:-$d/arxiv-n1}
e=metal/transfer
export PYTHONPATH="$e:metal/emergence" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
unset PYTHONOPTIMIZE
mkdir -p "$b"
if [[ ! -s "$b/rows.json" ]]; then
  "$py" "$e/catalog.py" "$b" 1 35
  "$py" "$e/collect.py" "$b" 8
  "$py" "$e/prepare.py" "$b"
fi
bash metal/emergence/build.sh "$b"
"$py" "$e/prepare.py" "$b" "$n"
"$py" "$e/search.py" "$b" "$n" -1
for i in 0 2 4; do
  "$py" "$e/search.py" "$b" "$n" "$i" &
  first=$!
  "$py" "$e/search.py" "$b" "$n" "$((i+1))"
  wait "$first"
done
"$py" "$e/evaluate.py" "$b"
"$py" "$e/report.py" "$b"
"$py" "$e/verify.py" "$b"
"$py" "$e/benchmark.py" "$b"
"$py" "$e/journal.py" "$b"
