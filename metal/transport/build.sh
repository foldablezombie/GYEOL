#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p "$1/bin"
sdk="$(xcode-select -p)/SDKs/MacOSX.sdk"
if [[ ! -d "$sdk" ]]; then sdk="$(xcrun --sdk macosx --show-sdk-path)"; fi
clang++ -std=c++17 -O3 -Wall -Wextra -isysroot "$sdk" -fobjc-arc metal/transport/main.mm -framework Metal -framework Foundation -o "$1/bin/transport"
