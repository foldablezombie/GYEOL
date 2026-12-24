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
  cat metal/isomorphism/score.metal
  echo ')METAL";'
} > "$out/source.inc"
clang++ "${flags[@]}" -fobjc-arc -I"$out" metal/isomorphism/engine.mm -framework Metal -framework Foundation -o "$out/isomorphism"
