#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
input=${1:?expected directory with 0.gz}
tensor=${2:?expected completed tensor run}
constraint=${3:?expected completed constraint run}
intrinsic=${4:?expected completed intrinsic run}
out=${5:?expected fresh output path}
py=${6:?expected Python with NumPy SciPy Zstandard}
viewer=${7:?expected existing directory with map.json, tensor.json, motion.json and constraint.json}
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
unset PYTHONOPTIMIZE
test -s "$input/0.gz"
test -s "$tensor/base/corpus/counts.npz"
test -s "$viewer/map.json"
test -s "$viewer/tensor.json"
test -s "$viewer/motion.json"
test -s "$viewer/constraint.json"
test -s "$constraint/strict/time/laws.json"
test -s "$viewer/intrinsic.json"
test -s "$intrinsic/strict/time/42/J7.jc"
mkdir "$out"
src=metal/relative
bash "$src/build.sh" "$out"
"$py" "$src/engine.py" "$out"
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
parts=(strict/time time random)
"$py" metal/intrinsic/reference.py "$tensor" "$constraint" "$out" "${parts[@]}"
"$py" "$src/law.py" "$tensor" "$constraint" "$out" "${parts[@]}"
"$py" "$src/experiment_k.py" "$tensor" "$constraint" "$out" "$intrinsic" "${parts[@]}"
"$py" "$src/online.py" "$tensor" "$constraint" "$out"
"$py" "$src/report_k.py" "$tensor" "$constraint" "$out" --dimensions
"$py" "$src/bench_k.py" "$tensor" "$constraint" "$out" "${parts[@]}"
"$py" "$src/report_k.py" "$tensor" "$constraint" "$out" "$viewer"
"$py" metal/predictive/viewer/build.py "$viewer"
