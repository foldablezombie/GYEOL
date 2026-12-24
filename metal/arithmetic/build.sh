#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
out=$1
src=metal/arithmetic
mkdir -p "$out"
sdk="$(xcode-select -p)/SDKs/MacOSX.sdk"
if [[ ! -d "$sdk" ]]; then sdk="$(xcrun --sdk macosx --show-sdk-path)"; fi
compile() { clang++ -std=c++17 -isysroot "$sdk" -O3 -Wall -Wextra -pthread "$@"; }
compile "$src/baseline.cpp" -framework Accelerate -o "$out/sim"
{ echo 'static const char shaderSource[] = R"METAL(';cat metal/residual/residual.metal; echo ')METAL";'; } > "$out/source.inc"
compile -fobjc-arc -I"$out" metal/residual/engine.mm -framework Metal -framework Foundation -o "$out/hierarchy"
{ echo 'static const char shaderSource[] = R"METAL(';cat "$src/flow.metal";echo ')METAL";'; } > "$out/flow.inc"
compile -fobjc-arc -I"$out" "$src/engine.mm" -framework Metal -framework Foundation -o "$out/flow"
compile -fobjc-arc -I"$out" "$src/predict.mm" -framework Metal -framework Foundation -o "$out/predict"
