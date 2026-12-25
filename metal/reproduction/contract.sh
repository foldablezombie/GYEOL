#!/bin/bash
set -euo pipefail
a=data-local/experiments/multi-t1
t=metal/reproduction
clang++ -std=c++17 -isysroot "$(xcode-select -p)/SDKs/MacOSX.sdk" -O3 -Wall -Wextra "$t/features.cpp" -o "$a/features.bin"
/usr/bin/time -l "$a/features.bin" data-local/experiments/multi-q1 "$a" 2>"$a/features.time"
VECLIB_MAXIMUM_THREADS=1 /usr/bin/time -l "$a/ane/bin/python" "$t/ane.py" "$a" >"$a/ane.log" 2>"$a/ane.time"
cat "$a/ane.json"
