#!/usr/bin/env bash
set -euo pipefail
prefix=$(realpath "${1:?OpenBLAS prefix}")
case "${4:-inductor}" in
    sparse|unified) if [[ "$4" == unified ]]; then task=$(realpath "$2"); fi; SCORCH_SRC=$(realpath "${SCORCH_SRC:?Scorch checkout}") ;;
    relax|inductor) task=$(realpath "${2:?KernelBench Level 2 task 51}") ;;
    *) echo "expected inductor, relax, sparse or unified" >&2; exit 2 ;;
esac
out=$(realpath -m "${3:?new output directory}")
mkdir -p "$(dirname "$out")"
cd "$(dirname "$0")"
mkdir "$out"
mkdir "$out/src"
cp -R ../../compiler/folda ../../compiler/arm_cpu "$out/src"
cp *.py *.cpp *.sh "$out/src"
if [[ -n "${task:-}" ]]; then cp "$task" "$out/src/task.py"; fi
cd "$out"
export OMP_NUM_THREADS=${THREADS:-4} MKL_NUM_THREADS=${THREADS:-4} OPENBLAS_NUM_THREADS=${THREADS:-4}
export OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE TORCHINDUCTOR_COMPILE_THREADS=1
export LD_LIBRARY_PATH="$prefix/lib:${LD_LIBRARY_PATH:-}"
export TORCHINDUCTOR_CACHE_DIR=$(mktemp -d)
trap 'rm -rf "$TORCHINDUCTOR_CACHE_DIR"' EXIT
export PYTHONPATH="$PWD/src"
py=${PYTHON:-python3}
cxx=${CXX:-g++}
flags=(-std=c++17 -O3 -march=native -fopenmp -fPIC -I"$prefix/include" -Isrc)
{
    "$py" -V; "$py" -m pip freeze | grep -E "^(torch|apache-tvm|apache-tvm-ffi|numpy|ninja)==" || true
    date -u; lscpu; taskset -pc $$; "$cxx" --version
    printf '%s ' "${flags[@]}"; echo
    cat "$prefix/config" "$prefix/revision"
    sha256sum "$prefix/lib/libopenblas.so"
} > device.txt
"$cxx" "${flags[@]}" -S src/bridge.cpp -o bridge.s
"$cxx" -shared -fopenmp bridge.s -L"$prefix/lib" -lopenblas -o bridge.so
ldd bridge.so >> device.txt
[[ "$(ldd bridge.so | awk '/libopenblas\.so/ {print $3}')" -ef "$prefix/lib/libopenblas.so" ]] || { echo "Wrong OpenBLAS runtime. Check your compiler RPATH." >&2; exit 1; }
entry=bench.py
if [[ "${4:-}" == sparse || "${4:-}" == unified ]]; then
    entry=sparse.py
    export TORCH_EXTENSIONS_DIR=$TORCHINDUCTOR_CACHE_DIR
    git -C "${SCORCH_SRC:?Scorch checkout}" rev-parse HEAD >scorch.rev
    export PYTHONPATH="$PYTHONPATH:$SCORCH_SRC/src"
fi
if [[ "${4:-}" == relax || "${4:-}" == unified ]]; then
    entry=peer.py
    if [[ "$4" == unified ]]; then entry=unified.py; fi
    export TVM_NUM_THREADS="$OMP_NUM_THREADS" TVM_FFI_DISABLE_TORCH_C_DLPACK=1
    : "${TVM_CPU:?LLVM CPU model name required}"
fi
case "${FOLDA_PHASE:-screen}" in
    screen) seeds="151 383 751"; if [[ "$entry" == unified.py ]]; then seeds="2081 2441 2801"; fi ;;
    verify) [[ "$entry" == peer.py ]] || exit 2; seeds="1019 1223 1549" ;;
    *) exit 2 ;;
esac
for seed in $seeds;do
    "$py" -Bu "src/$entry" "$seed" 2>>errors.log
done
(cd "$TORCHINDUCTOR_CACHE_DIR" && find . -type f \( -name '*.py' -o -name '*.cpp' \) |tar -czf "$out/${4:-inductor}.tgz" -T -)
find . -type f ! -name results.sha256 | sort | xargs sha256sum >results.sha256
