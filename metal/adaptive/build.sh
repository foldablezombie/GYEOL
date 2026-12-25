set -eu
cd "$(dirname "$0")/../.."
sdk="${SDKROOT:-$(xcode-select -p)/SDKs/MacOSX.sdk}"
clang++ -std=c++17 -O3 -Wall -Wextra -isysroot "$sdk" metal/adaptive/engine.cpp -o "$1/engine"
clang++ -std=c++17 -O3 -Wall -Wextra -isysroot "$sdk" metal/adaptive/retrieve.cpp -o "$1/retrieve"
clang++ -std=c++17 -O3 -Wall -Wextra -isysroot "$sdk" -fobjc-arc metal/adaptive/gpu.mm -framework Metal -framework Foundation -o "$1/gpu"
