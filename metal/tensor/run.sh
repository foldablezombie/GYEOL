#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
src=metal/tensor
input=${1:?expected directory containing 0.gz}
out=${2:?expected new output directory}
py=${3:?expected Python path}
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
test -r "$input/0.gz"
mkdir -p "$(dirname "$out")"
mkdir "$out"
bash "$src/build.sh" "$out"
"$py" "$src/test_tensor.py" "$out"
bash metal/transport/run.sh "$input" "$out/base" "$py"
for stage in select_tensor experiment profile_tensor summarize compare_backends; do
    "$py" "$src/$stage.py" "$out"
done
