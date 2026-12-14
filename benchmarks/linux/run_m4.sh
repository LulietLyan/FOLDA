#!/usr/bin/env bash
# Apple counterpart of the Relax graph comparison.
set -euo pipefail
task=${1:?KernelBench Level 2 task 51}
out=${2:?new output directory}
base=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$(dirname "$out")"
mkdir "$out"
mkdir "$out/src"
cp -R "$base"/../../compiler/{folda,arm_cpu} "$out/src"
cp "$base"/*.py "$base"/*.cpp "$base"/run_m4.sh "$out/src"
case "${3:-relax}" in
    relax) entry=peer.py; cp "$task" "$out/src/task.py" ;;
    sparse|unified)
        entry=sparse.py
        if [[ "$3" == unified ]]; then entry=unified.py; cp "$task" "$out/src/task.py"; fi
        SCORCH_SRC=$(cd "${SCORCH_SRC:?Scorch checkout}" && pwd)
        git -C "$SCORCH_SRC" rev-parse HEAD >"$out/scorch.rev"
        ;;
    *) exit 2 ;;
esac
cd "$out"
export PYTHONPATH="$PWD/src"
export TVM_FFI_DISABLE_TORCH_C_DLPACK=1 TVM_NUM_THREADS=4 OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4
if [[ "$entry" == sparse.py || "$entry" == unified.py ]]; then
    export PYTHONPATH="$PYTHONPATH:$SCORCH_SRC/src"
    export TORCH_EXTENSIONS_DIR="$PWD/generated"
fi
export TVM_CPU=${TVM_CPU:-apple-m4}
py=${PYTHON:-python3}
flags=(-std=c++20 -O3 -mcpu=apple-m4 -Isrc -fPIC)
{
    date -u; sw_vers; sysctl machdep.cpu.brand_string hw.memsize; clang++ --version
    printf '%s ' "${flags[@]}"; echo
    "$py" -V; "$py" -m pip freeze
} >device.txt
clang++ "${flags[@]}" -S src/bridge.cpp -o bridge.s
clang++ -dynamiclib -mcpu=apple-m4 bridge.s -framework Accelerate -o bridge.so
otool -L bridge.so >>device.txt
case "${FOLDA_PHASE:-screen}" in
    screen) seeds="151 383 751"; if [[ "$entry" == unified.py ]]; then seeds="2081 2441 2801"; fi ;;
    verify) [[ "$entry" == peer.py ]] || exit 2; seeds="1019 1223 1549" ;;
    *) exit 2 ;;
esac
for seed in $seeds; do
    "$py" -Bu "src/$entry" "$seed" 2>>errors.log
done
find . -type f ! -name results.sha256 | sort | xargs shasum -a 256 >results.sha256
