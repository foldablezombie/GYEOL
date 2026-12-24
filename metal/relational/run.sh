#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
input=${1:?expected directory with 0.gz}
tensor=${2:?expected completed tensor run}
out=${3:?expected fresh output path}
py=${4:?expected Python with NumPy SciPy Zstandard}
viewer=${5:?expected existing directory with map.json and tensor.json}
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
unset PYTHONOPTIMIZE
test -s "$input/0.gz"
test -s "$tensor/base/corpus/counts.npz"
test -s "$viewer/map.json"
test -s "$viewer/tensor.json"
mkdir "$out"
src=metal/relational
bash "$src/build.sh" "$out"
"$py" "$src/test_response.py" "$out"
"$py" metal/predictive/corpus.py "$input" "$out/corpus"
for name in ids.txt directed.tsv texts.jsonl rules.jsonl; do
    cmp "$out/corpus/$name" "$tensor/base/corpus/$name"
done
"$py" - "$out/corpus/counts.npz" "$tensor/base/corpus/counts.npz" <<'CHECK'
from scipy import sparse
import sys
a,b=map(sparse.load_npz,sys.argv[1:])
assert a.shape==b.shape and (a!=b).nnz==0
CHECK
for step in structure calibrate audit experiment control; do
    "$py" "$src/$step.py" "$tensor" "$out"
done
"$py" "$src/report.py" "$tensor" "$out" "$viewer"
"$py" metal/predictive/viewer/build.py "$viewer"
