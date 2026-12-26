#!/bin/bash
set -euo pipefail
a=metal/grammar_space
d=data-local/experiments
o=$d/multi-aa1
l=$d/induction/lean-4.16.0-darwin_aarch64/bin/lean
export LEAN_PATH="$o"
"$l" -o "$o/Grammar.olean" metal/induction/Grammar.lean
"$l" -o "$o/Transitions.olean" "$a/Transitions.lean"
"$l" "$a/Loss.lean"
