#!/usr/bin/env bash
set -eo pipefail
umask 077
exec > job.log 2>&1
mkdir raw
date
hostname
uname -smr
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
if [[ $(uname) = Darwin ]]; then
    sysctl hw.model hw.memsize hw.ncpu hw.cachelinesize hw.pagesize machdep.cpu.brand_string
    sysctl -a | grep -E '^hw.(perflevel|optional.(arm.FEAT_(SME|SVE)|neon))'
    sw_vers
    py=${PYTHON:-python3}
    clang++ --version
    set -x
    clang++ -O3 -fPIC -std=c++17 -mcpu=apple-m4 -ffp-contract=off -fno-math-errno -S bridge.cpp -o bridge.s
    clang++ -mcpu=apple-m4 -dynamiclib bridge.s -framework Accelerate -o bridge.so
    otool -L bridge.so
    shasum -a 256 *.py bridge.* run.sh > records.sha256
else
    for attempt in {1..90}; do
        [[ -s cpus ]] && break
        sleep 1
    done
    taskset -pc "$(cat cpus)" $$
    source ./toolchain.sh
    py="$suite/baseline-python/bin/python"
    cpu=$(python3 -c 'import os; print(min(os.sched_getaffinity(0)))')
    taskset -pc "$cpu" $$
    export LD_LIBRARY_PATH="$PWD/../blas/lib:$LD_LIBRARY_PATH"
    cat /sys/devices/system/cpu/cpu"$cpu"/regs/identification/midr_el1
    grep -m1 Features /proc/cpuinfo
    for entry in /sys/bus/event_source/devices/armv8_pmuv3_0/events/*; do
        echo "$(basename "$entry") $(cat "$entry")"
    done > aliases.txt
    set -x
    "$CXX" -std=c++17 -O3 -fPIC -ffp-contract=off -fno-math-errno -march=armv9-a+sve2 -I../blas/include -S bridge.cpp -o bridge.s
    "$CXX" -march=armv9-a+sve2 -shared bridge.s -L../blas/lib -lopenblas -o bridge.so
    sha256sum ../blas/lib/libopenblas.so
    ldd bridge.so
    sha256sum *.py bridge.* run.sh > records.sha256
fi
"$py" -c 'import torch,importlib.util as util;print(torch.__config__.show(),{name:bool(util.find_spec(name)) for name in ["tvm","scorch","torch._inductor"]})'
for seed in 319 442 589 631 787; do
    "$py" -u bench.py "$seed"
done
date
echo complete
