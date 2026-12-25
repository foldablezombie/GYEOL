set -eu
cd "$(dirname "$0")/../.."
sdk="${SDKROOT:-$(xcode-select -p)/SDKs/MacOSX.sdk}"
clang++ -std=c++17 -O3 -Wall -Wextra -isysroot "$sdk" metal/coding/range.cpp -o "$1/range"
clang++ -std=c++17 -O3 -Wall -Wextra -isysroot "$sdk" -fobjc-arc metal/coding/search.mm -framework Metal -framework Foundation -o "$1/search"
