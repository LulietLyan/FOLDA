#!/bin/bash
# Run after fixed.sh. Keep both assembly files to check emitted loops.
set -euo pipefail
umask 077
ulimit -c 0
py=${PYTHON:-python3}
export PYTHONPATH="$PWD/compiler:$PWD/experiments/paper:$PWD/experiments/kernelbench"
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir layout
for mode in flat packed; do
    flag=""
    if [ "$mode" = flat ]; then flag="-DFOLDA_ROW_MAJOR"; fi
    clang++ -std=c++20 -O3 -ffp-contract=off -fno-strict-aliasing -mcpu=apple-m4+sme-f64f64 \
        $flag -S compiler/folda/readout_blocked.cpp -o "$mode.s"
    clang++ -mcpu=apple-m4+sme-f64f64 -dynamiclib tiles.s "$mode.s" -o "$mode.dylib"
done
cmp packed.s blocked.s
for seed in 19417 19447 19469 19489 19501; do
    "$py" -Bu experiments/demand_space/fixed_layout.py "$seed"
done
shasum -a 256 compiler/folda/readout_blocked.cpp experiments/demand_space/fixed_layout.{py,sh} \
    packed.s flat.s layout/*.json > layout.sha256
