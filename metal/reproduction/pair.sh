#!/bin/bash
set -euo pipefail
a=data-local/experiments/multi-t1
t=metal/reproduction
clang++ -O3 -std=c++17 -isysroot "$(xcode-select -p)/SDKs/MacOSX.sdk" -fobjc-arc "$t/pair.mm" -framework Metal -framework Foundation -o "$a/pair"
for model in T6 T7;do
 /usr/bin/time -l "$a/pair" "$a" data-local/experiments/multi-r1 "$model" >"$a/$model.csv" 2>"$a/$model.time"
done
cmp "$a/T6.pairs" "$a/T7.pairs"
cat "$a/T6.csv" "$a/T7.csv"
