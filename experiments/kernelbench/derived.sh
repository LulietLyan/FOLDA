#!/usr/bin/env bash
set -euo pipefail
mkdir derived
export PYTHONHASHSEED=0 CXX=clang++ TORCHINDUCTOR_COMPILE_THREADS=1
export TORCHINDUCTOR_CACHE_DIR="$PWD/cache"
export OMP_PREFIX=${OMP_PREFIX:-/opt/homebrew/opt/libomp}
export CPATH="$OMP_PREFIX/include" LIBRARY_PATH="$OMP_PREFIX/lib"
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for seed in 127 331 659; do
    "${PYTHON:-python3}" -Bu experiments/kernelbench/derived.py "$seed"
done
shasum -a 256 derived/*.json experiments/kernelbench/derived.* > derived.sha256
