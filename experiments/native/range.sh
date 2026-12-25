#!/usr/bin/env bash
# On Linux submit as donau.sh with FOLDA_TEAM=4.
set -eu -o pipefail
umask 077
mkdir sweep
exec >sweep/job.log 2>&1
ulimit -c 0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
flags=(-std=c++17 -O3 -fPIC -pthread -fno-fast-math -ffp-contract=off -fno-math-errno -Icompiler)
if [[ $(uname) == Darwin ]]; then
    cxx=clang++
    py=$PYTHON
    link=(-dynamiclib)
    sw_vers
    sysctl machdep.cpu.brand_string hw.memsize
else
    for i in {1..90}; do test -s cpus && break; sleep 1; done
    taskset -pc "$(cat cpus)" $$
    source ./toolchain.sh
    cxx=$CXX
    py="$suite/baseline-python/bin/python"
    link=(-shared -Wl,-z,defs)
    if test -s experiments/native/rt/builtins.a; then
        echo '61f794305237e4c0e5f9497ffbf7d8ed433837c7513095b8f11a0df160090e0e  experiments/native/rt/builtins.a' | sha256sum -c -
        link+=(experiments/native/rt/builtins.a)
    fi
    lscpu
fi
"$cxx" --version
"$py" -V
set -x
"$cxx" "${flags[@]}" -march=armv8-a+sme -c compiler/folda/gemm_sme.cpp -o sweep/sme.o
"$cxx" "${flags[@]}" -march=armv8-a+simd -DFOLDA_NATIVE compiler/folda/gemm.cpp sweep/sme.o \
    experiments/native/range_team.cpp "${link[@]}" -o sweep/native.so
if [[ $(uname) == Darwin ]]; then
    { otool -L sweep/native.so; nm -u sweep/native.so; } >sweep/deps
else
    { readelf -d sweep/native.so; nm -Du sweep/native.so; } >sweep/deps
fi
if grep -Eiq 'Accelerate|blas|[sd]gem[mv]|vDSP' sweep/deps; then exit 1; fi
shasum -a 256 inputs/*.bin compiler/folda/{row_range.py,graph_cost.py,gemm*,row_queue.h} \
    experiments/native/{range.sh,range_run.py,range_team.cpp,range_policy.py,schedules.json} \
    experiments/pipeline/portable.cpp sweep/native.so >sweep/manifest
if [[ ${1:-} == --check-panels ]]; then
    "$py" -Bu experiments/native/panel_check.py sweep/native.so
elif [[ ${1:-} == --transfer ]]; then
    shift
    shasum -a 256 compiler/folda/row_layout.py experiments/native/transfer*.py >>sweep/manifest
    if [[ $# -gt 0 ]]; then shasum -a 256 heldout/*.bin >>sweep/manifest; fi
    "$py" -Bu experiments/native/transfer.py "$@"
else
    "$py" -Bu experiments/native/range_run.py "$@"
fi
