#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
b=metal/adaptive
d=data-local/experiments
h="$d/multi-p1"
z="$d/multi-q1"
y="$d/multi-r1"
p="$d/iso-v1/env/bin/python"
export PYTHONPATH="$b:metal/coding:metal/portability:metal/transfer:metal/emergence"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
mkdir -p "$y"
if [ "$#" -eq 0 ]; then
  set -- build freeze history retrieve gpu select archive suffix report
fi
for task in "$@"; do
  echo "R experiment — $task"
  case "$task" in
    build)
      bash "$b/build.sh" "$y"
      "$y/engine"
      ;;
    freeze)
      "$p" "$b/freeze.py" "$h" "$z" "$y" > "$y/prep.log"
      ;;
    history|archive|suffix)
      "$y/engine" "$h" "$z" "$y" "$task" > "$y/$task.log"
      ;;
    retrieve)
      "$y/retrieve" "$z" "$y" > "$y/retrieve.log"
      ;;
    gpu)
      "$y/gpu" "$b/predict.metal" "$z" "$y" > "$y/gpu.log"
      "$y/gpu" "$b/predict.metal" "$z" "$y" cohort > "$y/cohort.log"
      ;;
    select)
      "$p" "$b/select_r.py" "$z" "$y" > "$y/selection.log"
      ;;
    report)
      "$p" "$b/measure.py" "$h" "$z" "$y"
      node "$b/verify.js"
      ;;
    *) echo "Unknown task $task" >&2; exit 2 ;;
  esac
done
