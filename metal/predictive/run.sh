#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
src=metal/predictive
input=$1
out=$2
python_bin=$3
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
test -r "$input/0.gz"
mkdir -p "$(dirname "$out")"
mkdir "$out"
"$python_bin" "$src/test_predictive.py"
bash metal/arithmetic/build.sh "$out/bin"
bash "$src/build.sh" "$out/bin"
"$python_bin" "$src/corpus.py" "$input" "$out/corpus"
for stage in setup_data train bodies storage measure verify report plot; do
    "$python_bin" "$src/$stage.py" "$out"
done
