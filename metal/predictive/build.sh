#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
out=$1
mkdir -p "$out"
sdk="$(xcode-select -p)/SDKs/MacOSX.sdk"
if [[ ! -d "$sdk" ]]; then sdk="$(xcrun --sdk macosx --show-sdk-path)"; fi
{ echo 'static const char source[] = R"METAL('; cat metal/predictive/conditional.metal; echo ')METAL";'; } > "$out/conditional.inc"
clang++ -std=c++17 -O3 -Wall -Wextra -isysroot "$sdk" -fobjc-arc -I"$out" metal/predictive/engine.mm -framework Metal -framework Foundation -o "$out/conditional"
