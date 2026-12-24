#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
src=metal/transport
input=${1:?expected directory with 0.gz}
out=${2:?expected new output directory}
py=${3:?expected python path}
export PYTHONDONTWRITEBYTECODE=1
unset PYTHONOPTIMIZE
test -r "$input/0.gz"
mkdir -p "$(dirname "$out")"
mkdir "$out"
bash metal/predictive/build.sh "$out/bin"
bash "$src/build.sh" "$out"
"$py" "$src/test_transport.py" "$out"
"$py" "$src/prepare_runs.py" "$input" "$out"
for stage in tune bench; do
    "$py" "$src/$stage.py" "$out" random time strict/time
done
"$py" "$src/report.py" "$out"
"$py" "$src/controls.py" "$out"
"$py" "$src/verify.py" "$out"
