#!/usr/bin/env bash
# Build the native graph library and time Qwen fusion operators.
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
mkdir -p fusion
exec >fusion/ops.log 2>&1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
py=${PYTHON:-python3}
flags=(-std=c++17 -O2 -fPIC -ffp-contract=off -fno-fast-math -pthread -mcpu=apple-m4)
clang++ --version
"$py" -V
set -x
clang++ "${flags[@]}" -march=armv8-a+sme -c compiler/folda/gemm_sme.cpp -o fusion/sme.o
clang++ "${flags[@]}" -march=armv8-a+simd compiler/folda/gemm.cpp fusion/sme.o -dynamiclib -o fusion/native.so
{ otool -L fusion/native.so; nm -u fusion/native.so; } > fusion/deps
if grep -Eiq 'Accelerate|blas|[sd]gem[mv]|vDSP' fusion/deps; then exit 1; fi
mode=${1:-run}
if [ "$mode" = probe ]; then
  PYTHONPATH=compiler "$py" -Bu benchmarks/native/fusion_ops.py fusion/native.so fusion/ops-probe.jsonl probe
else
  PYTHONPATH=compiler "$py" -Bu benchmarks/native/fusion_ops.py fusion/native.so fusion/ops.jsonl
fi
