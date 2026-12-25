#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
q=metal/coding
d=data-local/experiments
h="$d/multi-p1"
z="$d/multi-q1"
p="$d/iso-v1/env/bin/python"
export PYTHONPATH="$q:metal/portability:metal/transfer:metal/emergence"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
mkdir -p "$z"
if [ "$#" -eq 0 ]; then
  set -- build controls choose search solo archive audit suffix layout report
fi
for stage in "$@"; do
  echo "Q experiment — $stage"
  case "$stage" in
    build)
      bash "$q/build.sh" "$z"
      "$z/range"
      ;;
    controls)
      "$p" "$q/baselines.py" "$h" "$z" inputs rank archives >"$z/base.log"
      ;;
    choose|solo|archive|audit|suffix)
      log="$stage"
      if [ "$stage" = choose ]; then log=choice; fi
      "$z/range" "$h" "$z" "$stage" >"$z/$log.log"
      ;;
    search)
      "$z/search" "$q/compare.metal" "$z" >"$z/gpu.log"
      ;;
    layout)
      "$p" "$q/layout.py" "$z"
      ;;
    report)
      "$p" "$q/report.py" "$h" "$z"
      node "$q/verify.js"
      ;;
    *) echo "Unknown stage $stage" >&2; exit 2 ;;
  esac
done
