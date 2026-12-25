#!/usr/bin/env bash
# Linux: submit this script as donau.sh with FOLDA_TEAM=4.
set -euo pipefail
umask 077
mkdir graph
exec >graph/job.log 2>&1
ulimit -c 0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
flags=(-std=c++17 -O3 -fPIC -ffp-contract=off -fno-fast-math -pthread)
if [[ $(uname) == Darwin ]]; then
    py=${PYTHON:-python3}
    cxx=clang++
    link=(-dynamiclib)
    sw_vers
    sysctl machdep.cpu.brand_string hw.ncpu hw.memsize
else
    for i in {1..90}; do test -s cpus && break; sleep 1; done
    taskset -pc "$(cat cpus)" $$
    source ./toolchain.sh
    py="$suite/baseline-python/bin/python"
    cxx=$CXX
    flags+=(-DFOLDA_BIND_TEAM)
    link=(-shared -Wl,-z,defs)
    if test -s experiments/native/rt/builtins.a; then
        echo '61f794305237e4c0e5f9497ffbf7d8ed433837c7513095b8f11a0df160090e0e  experiments/native/rt/builtins.a' | sha256sum -c -
        link+=(experiments/native/rt/builtins.a)
    fi
    lscpu
    cpu=$(cut -d, -f1 cpus | cut -d- -f1)
    cat /sys/devices/system/cpu/cpu"$cpu"/cpufreq/scaling_governor || true
fi
"$cxx" --version
"$py" -V
set -x
"$cxx" "${flags[@]}" -march=armv8-a+sme -c compiler/folda/gemm_sme.cpp -o graph/sme.o
"$cxx" "${flags[@]}" -march=armv8-a+simd compiler/folda/gemm.cpp graph/sme.o "${link[@]}" -o graph/native.so
if [[ $(uname) == Darwin ]]; then
    { otool -L graph/native.so; nm -u graph/native.so; } > graph/deps
else
    { readelf -d graph/native.so; nm -Du graph/native.so; } > graph/deps
fi
if grep -Eiq 'Accelerate|blas|[sd]gem[mv]|vDSP' graph/deps; then exit 1; fi
shasum -a 256 compiler/folda/{arena.py,graph_cost.py,gemm*,native_linear.py,head_space.py} \
    experiments/native/cost_model.py graph/native.so > graph/manifest
"$py" -Bu experiments/native/cost_model.py
