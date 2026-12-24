#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
out="${1:-./sim_metal_3d}"
tmp="$(mktemp -d "${TMPDIR:-/tmp}/arithfield-build.XXXXXXXX")"
trap 'for file in "$tmp"/*; do if [ -f "$file" ]; then rm "$file"; fi; done; rmdir "$tmp"' EXIT
# Include the shader text in the executable. Metal compiles it on the target Mac.
{
  echo 'static const char shaderSource[] = R"AF_METAL('
  cat metal/pullback.metal metal/field.metal
  echo ')AF_METAL";'
} > "$tmp/source.inc"
sdk="$(xcode-select -p)/SDKs/MacOSX.sdk"
if [ ! -d "$sdk" ]; then sdk="$(xcrun --sdk macosx --show-sdk-path)"; fi
flags=(-isysroot "$sdk" -std=c++17 -O3 -Wall -Wextra -pthread)
clang++ "${flags[@]}" -fobjc-arc -I"$tmp" -c metal/pullback.mm -o "$tmp/metal.o"
clang++ "${flags[@]}" -DARITHFIELD_METAL sim_cosmic_3d.cpp "$tmp/metal.o" \
    -framework Accelerate -framework Metal -framework Foundation -o "$out"
