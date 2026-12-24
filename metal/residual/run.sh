#!/bin/bash
# Compare with the saved matching seeds from metal/MDL.md.
set -euo pipefail
cd "$(dirname "$0")/../.."
graph=${1:?graph directory}
old=${2:?prior MDL experiment directory}
out=${3:?new directory for results}
py=${PYTHON:-python3}
mkdir "$out"
metal/residual/build.sh "$out"
"$out/test"
"$py" -B metal/residual/smoke.py "$out"
for seed in 42 43 44; do
    tree="$old/full/metal_mdl-$seed-mdl-tree.bin"
    fixed="$old/fixed-$seed"
    if [[ ! -d "$fixed" ]]; then fixed="$old/fixed"; fi
    for mode in warm cold; do
        dir="$out/$mode-$seed"
        mkdir "$dir"
        args=()
        if [[ $mode == warm ]]; then
            args=("$old/controls/mera2-$seed.bin" "$fixed/metal_mdl_fixed-$seed.bin")
        fi
        "$out/engine" "$graph" "$tree" "$seed" 8 "$dir" ${args[@]+"${args[@]}"} > "$dir/time.csv"
        for stage in initial level2; do
            "$out/joint" "$graph/adj.bin" "$dir/$stage.bin" "$tree" "$seed" 3 \
                "$dir/$stage-curve.csv" > "$dir/$stage-joint.csv"
        done
        "$out/codec" "$graph" "$tree" "$seed" "$dir" > "$dir/subsets.csv"
        "$out/codec" "$graph" "$tree" "$seed" "$dir" fixed5 > "$dir/fixed5.csv"
        "$out/codec" unpack "$dir/selected.arh" "$dir/restored.bin"
        cmp "$dir/restored.bin" "$graph/adj.bin"
        shasum -a 256 "$dir/restored.bin" > "$dir/verified.txt"
        rm "$dir/restored.bin"
    done
done
"$py" -B metal/residual/evaluate.py "$graph" "$old" "$out"
"$py" -B metal/residual/summary.py "$graph" "$old" "$out"
