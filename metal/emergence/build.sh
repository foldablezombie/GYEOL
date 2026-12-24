set -eu
cd "$(dirname "$0")/../.."
sdk="${SDKROOT:-$(xcode-select -p)/SDKs/MacOSX.sdk}"
clang++ -std=c++17 -O3 -Wall -Wextra -isysroot "$sdk" metal/emergence/grammar.cpp -o "$1/grammar"
clang++ -std=c++17 -O3 -Wall -Wextra -isysroot "$sdk" -fobjc-arc metal/emergence/engine.mm -framework Metal -framework Foundation -o "$1/score"
clang++ -std=c++17 -O3 -Wall -Wextra -isysroot "$sdk" metal/emergence/slots.cpp -o "$1/slots"
