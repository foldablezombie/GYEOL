#!/bin/bash
set -euo pipefail
b=metal/states
d=data-local/experiments
a=$d/multi-t1/t0
w=$d/multi-s1
mkdir -p "$a"
cp "$w/meta" "$a/"
clang++ -O3 -std=c++17 -isysroot "$(xcode-select -p)/SDKs/MacOSX.sdk" -fobjc-arc "$b/gpu.mm" -framework Metal -framework Foundation -o "$a/gpu"
/usr/bin/time -l "$a/gpu" "$b/score.metal" "$d/multi-q1" "$d/multi-r1" "$a" >"$a/gpu.log" 2>"$a/gpu.time"
cmp "$a/scores" "$w/scores"
cmp "$a/support" "$w/support"
/usr/bin/time -l "$d/iso-v1/env/bin/python" "$b/select_s.py" "$d/multi-r1" "$a" > "$a/select.log" 2>"$a/select.time"
cmp "$a/share.ids" "$w/share.ids"
cmp "$a/suffix.ids" "$w/suffix.ids"
echo verified
