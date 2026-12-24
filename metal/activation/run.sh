#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
input=${1:?expected directory containing 0.gz}
tensor=${2:?expected completed T experiment}
constraint=${3:?expected completed I experiment}
relative=${4:?expected completed K experiment}
refinement=${5:?expected completed L experiment}
out=${6:?expected fresh output path}
py=${7:?expected Python with NumPy SciPy Zstandard}
viewer=${8:?expected L viewer directory}
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
unset PYTHONOPTIMIZE
test -s "$input/0.gz"
test -s "$viewer/refinement.json"
for part in strict/time time random; do
    test -s "$refinement/$part/L6.npy"
    test -s "$relative/$part/fit.json"
    test -s "$constraint/$part/laws.json"
    test -s "$tensor/base/$part/test.tsv"
done
mkdir "$out"
src=metal/activation
bash "$src/build.sh" "$out"
"$py" "$src/check.py" "$out"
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
"$py" "$src/law_m.py" "$tensor" "$constraint" "$relative" "$out"
"$py" "$src/run_m.py" "$tensor" "$refinement" "$out" "$constraint"
"$py" "$src/cumulative.py" "$tensor" "$out"
"$py" "$src/report_m.py" "$tensor" "$refinement" "$out" "$viewer"
"$py" metal/predictive/viewer/build.py "$viewer"
