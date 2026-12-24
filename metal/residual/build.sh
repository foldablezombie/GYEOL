#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
out="${1:?output directory}"
mkdir -p "$out"
sdk="$(xcode-select -p)/SDKs/MacOSX.sdk"
if [[ ! -d "$sdk" ]]; then sdk="$(xcrun --sdk macosx --show-sdk-path)"; fi
flags=(-O3 -std=c++17 -Wall -Wextra -isysroot "$sdk")
{
  echo 'static const char shaderSource[] = R"METAL('
  cat metal/residual/residual.metal
  echo ')METAL";'
} > "$out/source.inc"
clang++ "${flags[@]}" -fobjc-arc -I"$out" metal/residual/engine.mm -framework Metal -framework Foundation -o "$out/engine"
clang++ "${flags[@]}" metal/residual/codec.cpp -o "$out/codec"
clang++ "${flags[@]}" metal/joint_compression.cpp -o "$out/joint"
clang++ "${flags[@]}" -fobjc-arc -I"$out" metal/residual/test.mm -framework Metal -framework Foundation -o "$out/test"
