#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
s=metal/isomorphism
d=$1
py=$2
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$d"
"$s/build.sh" "$d"
"$py" "$s/fetch.py" "$d" metadata
"$py" "$s/fetch.py" "$d" papers 0
"$py" "$s/select_corpus.py" "$d" "$d/full" 500 0
"$py" "$s/features.py" "$d/full"
"$d/isomorphism" "$d/full" 500
"$py" "$s/verify.py" "$d/full" 0 249 499
"$py" "$s/analyze.py" "$d/full" "$d/results"
"$py" "$s/plot.py" "$d/results"
