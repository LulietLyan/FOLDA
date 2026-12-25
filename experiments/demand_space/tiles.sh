#!/bin/bash
# From a fresh copy of the repo with pinned KernelBench sources in level2/.
set -euo pipefail
umask 077
ulimit -c 0
py=${PYTHON:-python3}
export PYTHONPATH="$PWD/compiler:$PWD/experiments/paper:$PWD/experiments/kernelbench"
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir raw
{
    sw_vers
    sysctl machdep.cpu.brand_string hw.memsize hw.perflevel0.physicalcpu hw.perflevel0.l1dcachesize hw.perflevel0.l2cachesize hw.optional.arm.FEAT_SME2 hw.optional.arm.FEAT_SME_F64F64
    clang++ --version
    "$py" -B -c "import sys,torch; print(sys.version,torch.__version__)"
} | tee environment.txt
clang++ -std=c++20 -O3 -ffp-contract=off -fno-strict-aliasing -mcpu=apple-m4+sme-f64f64 \
  -S compiler/folda/readout_tiles.cpp -o tiles.s
clang++ -mcpu=apple-m4+sme-f64f64 -dynamiclib tiles.s -o tiles.dylib
grep -m1 'fmla.*za.d' tiles.s
for seed in 19417 19447 19469 19489 19501 127 331 659; do
    "$py" -Bu experiments/demand_space/tiles.py "$seed"
done
shasum -a 256 compiler/folda/{demand,demand_space,demand_groups,readout_tiles}.py \
  compiler/folda/readout_tiles.cpp experiments/demand_space/tiles.{py,sh} \
  experiments/paper/{measure,protocol,standalone}.py experiments/kernelbench/{derived,demands}.py \
  tiles.s tiles.dylib raw/*.json > tiles.sha256
