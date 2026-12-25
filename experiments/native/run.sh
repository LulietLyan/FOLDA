#!/usr/bin/env bash
# Launch from the project root in a fresh work directory. Linux via Donau only.
set -euo pipefail
umask 077
ulimit -c 0
mkdir dense
exec >dense/job.log 2>&1
export VECLIB_MAXIMUM_THREADS=4 OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=1
flags=(-O3 -std=c++17 -fPIC -ffp-contract=off -fno-fast-math -Icompiler -pthread)
if [[ $(uname) == Darwin ]]; then
    cxx=clang++
    py=${PYTHON:-python3}
    so=(-dynamiclib)
    runtime=(-lc++)
    blas=(-framework Accelerate)
    sw_vers
    sysctl hw.memsize hw.ncpu machdep.cpu.brand_string hw.perflevel0.l2cachesize
else
    for i in {1..90}; do test -s cpus && break; sleep 1; done
    taskset -pc "$(cat cpus)" $$
    test "$(nproc --all)" -ge 4
    lscpu
    cpu=$(cut -d, -f1 cpus | cut -d- -f1)
    cat /sys/devices/system/cpu/cpu"$cpu"/cpufreq/scaling_governor || true
    source ./toolchain.sh
    cxx=$CXX
    py=$suite/baseline-python/bin/python
    (cd .. && sha256sum -c lib.sha256)
    so=(-shared)
    flags+=(-DFOLDA_BIND_TEAM)
    runtime=(-Wl,-z,defs)
    # On hosts with an older libgcc, link the real SME ABI from compiler-rt.
    if test -f experiments/native/rt/builtins.a; then
        echo '61f794305237e4c0e5f9497ffbf7d8ed433837c7513095b8f11a0df160090e0e  experiments/native/rt/builtins.a' | sha256sum -c -
        runtime+=(experiments/native/rt/builtins.a)
    fi
    blas=(-I../blas/include -L../blas/lib -lopenblas "-Wl,-rpath,$(realpath ../blas/lib)" -ldl)
fi
"$cxx" --version
"$py" -V
set -x
"$cxx" "${flags[@]}" -march=armv8-a+sme -c compiler/folda/gemm_sme.cpp -o dense/sme.o
flags+=(-march=armv8-a+simd "${so[@]}")
"$cxx" "${flags[@]}" -DFOLDA_NATIVE compiler/folda/gemm.cpp dense/sme.o \
    experiments/pipeline/portable.cpp "${runtime[@]}" -o dense/native.so
"$cxx" "${flags[@]}" experiments/native/control.cpp experiments/pipeline/portable.cpp \
    "${blas[@]}" -o dense/control.so
if [[ $(uname) == Darwin ]]; then
    { otool -L dense/native.so; nm -u dense/native.so; } > dense/deps
else
    { readelf -d dense/native.so; nm -Du dense/native.so; } > dense/deps
fi
! grep -Eiq 'Accelerate|blas|[sd]gem[mv]|vDSP' dense/deps || exit 1
shasum -a 256 compiler/folda/{gemm*,row_queue.h,dense.py} experiments/pipeline/portable.cpp \
    experiments/native/*.{cpp,py,sh,json} dense/*.so > dense/manifest
"$py" -Bu experiments/native/run.py "$@"
