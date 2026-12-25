#!/bin/bash
set -euo pipefail
d=data-local/experiments
a=$d/multi-t1
t=metal/reproduction
clang++ -std=c++17 -isysroot "$(xcode-select -p)/SDKs/MacOSX.sdk" -O3 -Wall -Wextra "$t/codec.cpp" -o "$a/codec"
for stream in raw future; do
 /usr/bin/time -l "$a/codec" "$d/multi-p1" "$d/multi-q1" "$d/multi-s1" "$a" "$stream" > "$a/$stream.csv" 2>"$a/$stream.time"
 cat "$a/$stream.csv"
done
/usr/bin/time -l "$a/codec" unpack "$a/T7.arc" 2>"$a/unpack.time" | cmp - "$d/multi-p1/raw"
echo 'verified 40000' > "$a/pass"
