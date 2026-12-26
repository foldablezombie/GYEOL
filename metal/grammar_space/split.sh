#!/bin/bash
set -euo pipefail
d=data-local/experiments
o=$d/multi-aa1
i=metal/induction
py=$d/iso-v1/env/bin/python
for ds in sim real; do
 f=$o/$ds
 n=512
 if [[ $ds == real ]];then n=40000;fi
 "$py" "$i/archive.py" "$f/g6.gyl" | "$o/codec" split "$f/view" "$n"
done
"$py" "$i/archive.py" "$d/induction/g6.gyl" | "$o/codec" split "$o/real/full" 40000
