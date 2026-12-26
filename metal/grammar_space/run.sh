#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
d=data-local/experiments
o=$d/multi-aa1
a=metal/grammar_space
i=metal/induction
py=$d/iso-v1/env/bin/python
ane=$d/multi-t1/ane/bin/python
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cc=(clang++ -std=c++17 -isysroot "$(xcode-select -p)/SDKs/MacOSX.sdk" -O3 -I"$i" -ffp-contract=off)
mm=(-fobjc-arc -framework Foundation -framework Metal)
mkdir -p "$o"/{real,sim} "$a/results"
if (($#==0));then set -- build prepare split model bundle validate lean verify baseline devices reuse search geometry report web;fi
for phase in "$@";do
 echo "[$phase] $(date)"
 case $phase in
 build)
   for f in learn encode slots decode; do "${cc[@]}" "$i/$f.cpp" -o "$o/$f";done
   for f in codec verify reuse blocks;do "${cc[@]}" "$a/$f.cpp" -o "$o/$f";done
   for f in search devices counters;do "${cc[@]}" "${mm[@]}" "$a/$f.mm" -o "$o/$f";done;;
 split|baseline) bash "$a/$phase.sh";;
 prepare|model|bundle|validate|report) "$py" "$a/$phase.py";;
 lean) bash "$a/lean.sh" |tee "$a/results/lean.txt"
   if grep -q sorryAx "$a/results/lean.txt";then exit 1;fi;;
 verify) "$o/verify" "$o/sim/canonical" <"$o/sim/restored" >"$o/sim-verified.csv"
   "$o/verify" "$d/multi-p1/raw" <"$o/real/full.trim" >"$o/verified.csv";;
 devices)
   "$py" "$a/sharing.py"
   "$o/blocks" "$o" >"$a/results/native-build.csv"
   "$o/counters" >"$a/results/counters.txt"
   "$o/devices" "$o" "$a/predict.metal" >"$o/dev.csv"
   "$ane" "$a/neural.py" >"$o/ne.csv" 2>"$o/ne.log"
   for s in sim real;do cmp "$o/$s/expect" "$o/$s/metal.q"; cmp "$o/$s/expect" "$o/$s/ne.q";done;;
 reuse)
   "$o/reuse" "$o/sim/plain" 512 >"$o/sim/reuse.csv"
   "$o/reuse" "$o/real/plain" 40000 >"$o/real/reuse.csv";;
 search)
   for s in sim real;do f=$o/$s
     /usr/bin/time -l "$o/search" "$f" "$s" "$a/rank.metal" >"$f/paired.csv" 2>"$f/rank.log"
     cmp "$f/AA2.top" "$f/AA3.top";cmp "$f/AA6.top" "$f/AA7.top"
   done;;
 geometry) "$py" "$a/measure_space.py";;
 web) node "$a/verify.js"; "$py" metal/predictive_space/pack.py;;
 *) echo "Unknown phase $phase" >&2;exit 1;;
 esac
done
