#!/bin/bash
set -euo pipefail
a=data-local/experiments/multi-t1
t=metal/reproduction
clang++ -O3 -std=c++17 -isysroot "$(xcode-select -p)/SDKs/MacOSX.sdk" -fobjc-arc "$t/pair.mm" -framework Metal -framework Foundation -o "$a/pair"
for n in 32 96; do
 echo 'model,rep,pairs,build_ms,gpu_ms,dispatch_ms,total_ms,buffer_B,rss_B' > "$a/reps$n.csv"
 for model in T6 T7 T7 T6; do
   "$a/pair" "$a" data-local/experiments/multi-r1 "$model" "$n" | tail -n +2 >> "$a/reps$n.csv"
 done
done
