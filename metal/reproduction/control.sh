#!/bin/bash
set -euo pipefail
d=data-local/experiments
a=$d/multi-t1
t=metal/reproduction
clang++ -std=c++17 -isysroot "$(xcode-select -p)/SDKs/MacOSX.sdk" -O3 -Wall -Wextra "$t/control.cpp" -o "$a/control.bin"
PYTHONPATH=metal/emergence "$d/iso-v1/env/bin/python" -B "$t/match.py" "$d/multi-p1" "$d/multi-q1" "$a"
/usr/bin/time -l "$a/control.bin" "$d/multi-p1" "$d/multi-q1" "$a" > "$a/control.log" 2>"$a/control.time"
cat "$a/control.log"
