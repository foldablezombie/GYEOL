#!/bin/bash
set -euo pipefail
d=data-local/experiments
h=$d/multi-z1
y=$d/multi-y1
b=metal/sparse_memory
o=$d/multi-aa1/base
mkdir -p "$o"/{real,sim}
cp "$h/law" "$h/lookup" "$o/"
for s in sim real;do
 f=$o/$s
 cp "$h/$s/macros" "$f/"
 "$h/archive" strip "$h/$s/Z4.gzm" "$f/Y3.gyb" "$s"
 "$h/heads" "$o" "$s" Y3 > "$f/extract.log"
 cmp "$f/Y3.flat" "$h/$s/Y3.flat"
 "$h/cpu" "$o" "$y" "$s"
 cmp "$h/$s/Z7.top" "$f/Z7.top"
 "$h/gpu" "$o" "$y" "$s" "$b/postings.metal" > "$f/gpu.csv"
 cmp "$h/$s/Z7.top" "$f/Z7.gpu"
done
