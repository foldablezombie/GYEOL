#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
bash metal/refinement/build.sh "$1"
sdk="${SDKROOT:-$(xcode-select -p)/SDKs/MacOSX.sdk}"
if [[ ! -d "$sdk" ]]; then sdk="$(xcrun --sdk macosx --show-sdk-path)"; fi
clang++ -std=c++17 -O3 -Wall -Wextra -isysroot "$sdk" -fobjc-arc metal/activation/engine.mm -framework Metal -framework Foundation -o "$1/bin/activate"
