#!/bin/bash
# Run in the same environment as tiles.sh, with data/paper/main.jsonl present.
set -euo pipefail
umask 077
ulimit -c 0
py=${PYTHON:-python3}
export PYTHONPATH="$PWD/compiler:$PWD/experiments/paper:$PWD/experiments/kernelbench"
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir fixed
clang++ -std=c++20 -O3 -ffp-contract=off -fno-strict-aliasing -mcpu=apple-m4+sme-f64f64 -S compiler/folda/readout_tiles.cpp -o tiles.s
clang++ -std=c++20 -O3 -ffp-contract=off -fno-strict-aliasing -mcpu=apple-m4+sme-f64f64 -S compiler/folda/readout_blocked.cpp -o blocked.s
clang++ -mcpu=apple-m4+sme-f64f64 -dynamiclib tiles.s blocked.s -o fixed.dylib
grep -m1 'fmla.*za.d' blocked.s
for seed in 19417 19447 19469 19489 19501 127 331 659; do
    "$py" -Bu experiments/demand_space/fixed.py "$seed"
done
shasum -a 256 compiler/folda/{demand,demand_space,demand_groups,readout_fixed,readout_tiles}.py \
  compiler/folda/{readout_blocked,readout_tiles}.cpp experiments/demand_space/{tiles.py,fixed.py,fixed.sh} \
  experiments/paper/{measure,protocol,standalone}.py experiments/kernelbench/{derived,demands}.py \
  data/paper/main.jsonl data/kernelbench/derived.jsonl tiles.s blocked.s fixed.dylib fixed/*.json > fixed.sha256
