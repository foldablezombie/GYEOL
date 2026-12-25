#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
b=metal/states
d=data-local/experiments
p=$d/iso-v1/env/bin/python
h=$d/multi-p1
z=$d/multi-q1
r=$d/multi-r1
w=$d/multi-s1
mkdir -p "$w"
export PYTHONPATH=metal/adaptive:metal/coding:metal/portability:metal/transfer:metal/emergence
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
if [ "$#" -eq 0 ]; then
  set -- build test freeze audit solo gpu check select share suffix js_raw js_suffix control verify report
fi
for task in "$@"; do
 echo "S — $task"
 case "$task" in
 build)
   sdk="${SDKROOT:-$(xcode-select -p)/SDKs/MacOSX.sdk}"
   flags=(-std=c++17 -O3 -Wall -Wextra -isysroot "$sdk")
   for name in codec control test; do clang++ "${flags[@]}" "$b/$name.cpp" -o "$w/$name"; done
   clang++ "${flags[@]}" metal/adaptive/engine.cpp -o "$w/r7"
   clang++ "${flags[@]}" -fobjc-arc "$b/gpu.mm" -framework Metal -framework Foundation -o "$w/gpu"
   ;;
 test) "$w/test";;
 check) "$p" "$b/check_scores.py" "$z" "$r" "$w";;
 audit) "$w/r7" unpack "$r/R6.arc" "$w/r7.txt" | cmp - "$h/raw";;
 freeze) "$p" metal/adaptive/freeze.py "$h" "$z" "$w" | tee "$w/freeze.log";;
 solo|share|suffix|js_raw|js_suffix) "$w/codec" "$h" "$z" "$w" "$task" > "$w/$task.log";;
 gpu) "$w/gpu" "$b/score.metal" "$z" "$r" "$w" > "$w/gpu.log";;
 select) "$p" "$b/select_s.py" "$r" "$w" > "$w/select.log";;
 control)
   "$p" "$b/match.py" "$h" "$z" "$w"
   "$w/control" "$h" "$z" "$w" > "$w/control.log";;
 verify) "$w/codec" unpack "$w/S6.arc" | cmp - "$h/raw";;
 report) "$p" "$b/report_s.py" "$h" "$z" "$r" "$w"; node "$b/verify.js";;
 *) exit 2;;
 esac
done
