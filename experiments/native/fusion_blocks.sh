#!/usr/bin/env bash
# Build the native graph library and time FP16 fusion blocks.
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
mkdir -p fusion
exec >fusion/blocks.log 2>&1
mode=${1:-fp16}
unset VECLIB_MAXIMUM_THREADS OMP_NUM_THREADS OPENBLAS_NUM_THREADS
py=${PYTHON:-python3}
flags=(-std=c++17 -O2 -fPIC -ffp-contract=off -fno-fast-math -pthread -mcpu=apple-m4)
clang++ --version
"$py" -V
set -x
clang++ "${flags[@]}" -march=armv8-a+sme -c compiler/folda/gemm_sme.cpp -o fusion/sme.o
clang++ "${flags[@]}" -mcpu=apple-m4 -c compiler/folda/gemm_f16_sme.cpp -o fusion/f16sme.o
clang++ "${flags[@]}" -mcpu=apple-m4 compiler/folda/gemm.cpp compiler/folda/gemm_f16.cpp fusion/sme.o fusion/f16sme.o -dynamiclib -o fusion/native.so
{ otool -L fusion/native.so; nm -u fusion/native.so; } > fusion/deps
if grep -Eiq 'Accelerate|blas|[sd]gem[mv]|vDSP' fusion/deps; then exit 1; fi
if [ "$mode" = fp16-probe ]; then
  PYTHONPATH=compiler "$py" -Bu experiments/native/fusion_blocks.py fusion/native.so fusion/blocks-fp16-probe.jsonl fp16-probe
else
  PYTHONPATH=compiler "$py" -Bu experiments/native/fusion_blocks.py fusion/native.so fusion/blocks-fp16.jsonl fp16
fi
