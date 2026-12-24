#!/bin/sh
# Run from repository root on an Apple Silicon Mac with Metal.
set -eu
cd "$(dirname "$0")/../.."
a=metal/portability
h=data-local/experiments/multi-p1
mkdir -p "$h"
export PYTHONPATH="$a:metal/transfer:metal/emergence"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
p="data-local/experiments/iso-v1/env/bin/python"
case "$1" in
  fetch)
    "$p" "$a/get.py" "$h" pe 8 260
    "$p" "$a/get.py" "$h" acl 5 3290
    "$p" "$a/get.py" "$h" dhq 4
    "$p" "$a/journals.py" "$h"
    "$p" "$a/journals.py" "$h" extra
    "$p" "$a/journals.py" "$h" arts
    ;;
  links)
    "$p" "$a/links.py" "$h" arxiv
    "$p" "$a/corpus.py" "$h" fetch
    ;;
  prepare)
    bash "$a/build.sh" "$h"
    "$p" "$a/corpus.py" "$h"
    ;;
  fit)
    "$p" "$a/experiment.py" "$h" -1 0 1 2 3 4
    ;;
  evaluate)
    "$p" "$a/account.py" "$h" 3
    "$p" "$a/report_p.py" "$h"
    ;;
  *) echo 'usage: run.sh fetch|links|prepare|fit|evaluate' >&2; exit 2;;
esac
