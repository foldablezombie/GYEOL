#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
src=metal/arithmetic
input=$1
out=$2
python_bin=$3
export PYTHONDONTWRITEBYTECODE=1
test -r "$input/0.gz"
mkdir -p "$(dirname "$out")"
mkdir "$out"
"$python_bin" "$src/test_arithmetic.py"
bash "$src/build.sh" "$out"
"$python_bin" "$src/prepare.py" "$input" "$out"
for stage in content tree baselines model codec body_codec evaluate summarize; do
    "$python_bin" "$src/$stage.py" "$out"
done
