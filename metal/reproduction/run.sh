#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
t=metal/reproduction
d=data-local/experiments
a=$d/multi-t1
p=$d/iso-v1/env/bin/python
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=metal/emergence VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$a" "$t/results"
if [ "$#" -eq 0 ]; then
 set -- env t0 contract pair select audit codec control bench report test
fi
for job in "$@"; do
 echo "T / $job"
 case "$job" in
 env)
   python3 -m venv "$a/ane"
   "$a/ane/bin/python" -m pip install 'coremltools==9.0' 'numpy==1.26.4';;
 t0)
   bash "$t/t0.sh"
   clang++ -O3 -std=c++17 -isysroot "$(xcode-select -p)/SDKs/MacOSX.sdk" "$t/replay.cpp" -o "$a/replay"
   /usr/bin/time -l "$a/replay" >"$a/t0/replay.csv" 2>"$a/t0/replay.time";;
 contract) bash "$t/contract.sh";;
 pair) bash "$t/pair.sh";;
 select) /usr/bin/time -l "$p" "$t/select_t.py" "$a" >"$a/select.log" 2>"$a/select.time";;
 audit) "$p" "$t/audit.py" "$d";;
 codec) bash "$t/codec.sh";;
 control) bash "$t/control.sh";;
 bench)
   bash "$t/bench.sh"
   /usr/bin/time -l "$a/ane/bin/python" "$t/ane.py" "$a" bench >"$a/devices.log" 2>"$a/devices.time";;
 report) "$p" "$t/report.py" "$d";;
 test) node "$t/verify.js";;
 *) exit 2;;
 esac
done
