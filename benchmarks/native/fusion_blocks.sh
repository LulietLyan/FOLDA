#!/usr/bin/env bash
# Build the native graph library and time low-rank fusion blocks.
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
mkdir -p fusion
exec >fusion/blocks.log 2>&1
mode=${1:-run}
if [ "$mode" = mt ] || [ "$mode" = mt-probe ] || [ "$mode" = fp16 ] || [ "$mode" = fp16-probe ]; then
  unset VECLIB_MAXIMUM_THREADS OMP_NUM_THREADS OPENBLAS_NUM_THREADS
else
  export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
fi
py=${PYTHON:-python3}
torch_root=$("$py" -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).resolve().parent)')
export TRITON_LOCAL_LIBOMP_PATH=$torch_root
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$root/fusion/triton-cache}
flags=(-std=c++17 -O2 -fPIC -ffp-contract=off -fno-fast-math -pthread -mcpu=apple-m4)
clang++ --version
"$py" -V
set -x
clang++ "${flags[@]}" -march=armv8-a+sme -c compiler/folda/gemm_sme.cpp -o fusion/sme.o
clang++ "${flags[@]}" -mcpu=apple-m4 -c compiler/folda/gemm_f16_sme.cpp -o fusion/f16sme.o
clang++ "${flags[@]}" -mcpu=apple-m4 compiler/folda/gemm.cpp compiler/folda/gemm_f16.cpp fusion/sme.o fusion/f16sme.o -dynamiclib -o fusion/native.so
{ otool -L fusion/native.so; nm -u fusion/native.so; } > fusion/deps
if grep -Eiq 'Accelerate|blas|[sd]gem[mv]|vDSP' fusion/deps; then exit 1; fi
if [ "$mode" = probe ]; then
  PYTHONPATH=compiler "$py" -Bu benchmarks/native/fusion_blocks.py fusion/native.so fusion/blocks-probe.jsonl probe
elif [ "$mode" = extra ]; then
  PYTHONPATH=compiler "$py" -Bu benchmarks/native/fusion_blocks.py fusion/native.so fusion/blocks-extra.jsonl 32,64
elif [ "$mode" = mt-probe ]; then
  PYTHONPATH=compiler "$py" -Bu benchmarks/native/fusion_blocks.py fusion/native.so fusion/blocks-mt-probe.jsonl mt-probe
elif [ "$mode" = mt ]; then
  PYTHONPATH=compiler "$py" -Bu benchmarks/native/fusion_blocks.py fusion/native.so fusion/blocks-mt.jsonl mt
elif [ "$mode" = fp16-probe ]; then
  PYTHONPATH=compiler "$py" -Bu benchmarks/native/fusion_blocks.py fusion/native.so fusion/blocks-fp16-probe.jsonl fp16-probe
elif [ "$mode" = fp16 ]; then
  PYTHONPATH=compiler "$py" -Bu benchmarks/native/fusion_blocks.py fusion/native.so fusion/blocks-fp16.jsonl fp16
else
  PYTHONPATH=compiler "$py" -Bu benchmarks/native/fusion_blocks.py fusion/native.so fusion/blocks.jsonl
fi
