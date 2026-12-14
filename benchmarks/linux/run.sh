#!/usr/bin/env bash
set -euo pipefail
prefix=$(realpath "${1:?OpenBLAS prefix}")
task=$(realpath "${2:?KernelBench Level 2 task 51}")
out=$(realpath -m "${3:?new output directory}")
mkdir -p "$(dirname "$out")"
cd "$(dirname "$0")"
mkdir "$out"
mkdir "$out/src"
cp -R ../../compiler/folda ../../compiler/arm_cpu "$out/src"
cp *.py *.cpp *.sh "$out/src"
cp "$task" "$out/src/task.py"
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
    date -u; lscpu; taskset -pc $$; "$cxx" --version
    printf '%s ' "${flags[@]}"; echo
    cat "$prefix/config" "$prefix/revision"
    sha256sum "$prefix/lib/libopenblas.so"
} > device.txt
"$cxx" "${flags[@]}" -S src/bridge.cpp -o bridge.s
"$cxx" -shared -fopenmp bridge.s -L"$prefix/lib" -lopenblas -o bridge.so
ldd bridge.so >> device.txt
for seed in 151 383 751;do
    "$py" -Bu src/bench.py "$seed" 2>>errors.log
done
(cd "$TORCHINDUCTOR_CACHE_DIR" && find . -type f \( -name '*.py' -o -name '*.cpp' \) |tar -czf "$out/inductor.tgz" -T -)
find . -type f ! -name results.sha256 | sort | xargs sha256sum >results.sha256
