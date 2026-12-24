#!/bin/bash
# Run after the T, I and M experiments and their local viewer have been built.
set -euo pipefail
cd "$(dirname "$0")/../.."
d=${1:-data-local/experiments}
b=${2:?pass a new output directory as the second argument}
py=${3:-"$d/iso-v1/env/bin/python"}
a=metal/emergence
v="$d/arxiv-pred/viewer"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
unset PYTHONOPTIMIZE
for file in iso-v1/0.gz arxiv-t1/base/corpus/texts.jsonl arxiv-i1/strict/time/split.json arxiv-m1/strict/time/mixed128.npy arxiv-pred/viewer/activation.json; do
 test -s "$d/$file" || { echo "Missing $d/$file" >&2;exit 1; }
done
mkdir "$b"
bash "$a/build.sh" "$b"
"$py" "$a/data_n.py" "$d" "$b"
"$b/grammar" "$b"
"$b/slots" "$b"
"$py" "$a/score.py" "$d" "$b"
"$py" "$a/replay.py" "$d" "$b"
"$py" "$a/archive.py" "$b"
"$py" "$a/citations.py" "$d" "$b"
"$py" "$a/transfer.py" "$b"
"$py" "$a/formula.py" "$b"
"$py" "$a/control.py" "$d" "$b"
"$py" "$a/ablate.py" "$d" "$b"
"$py" "$a/prior.py" "$d" "$b"
"$py" "$a/report.py" "$b" "$v"
"$py" metal/predictive/viewer/build.py "$v"
