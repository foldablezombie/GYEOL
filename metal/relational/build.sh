#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
sdk="${SDKROOT:-$(xcode-select -p)/SDKs/MacOSX.sdk}"
if [[ ! -d "$sdk" ]]; then sdk="$(xcrun --sdk macosx --show-sdk-path)"; fi
mkdir -p "$1/bin"
for unit in tensor/main relational/response; do
  name=tensor
  if [[ "$unit" = relational/* ]]; then name=response; fi
  clang++ -std=c++17 -O3 -Wall -Wextra -isysroot "$sdk" -fobjc-arc "metal/$unit.mm" -framework Metal -framework Foundation -o "$1/bin/$name"
done
