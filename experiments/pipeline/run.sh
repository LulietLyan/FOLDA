#!/usr/bin/env bash
set -eo pipefail
umask 077
exec > job.log 2>&1
date
uname -smr
mkdir raw
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
flags=(-O3 -fPIC -ffp-contract=off -fno-math-errno -Icompiler -std=c++17 -pthread)
if [[ $(uname) == Darwin ]]; then
    py=${PYTHON:-python3}
    sw_vers
    sysctl hw.memsize machdep.cpu.brand_string hw.perflevel0.l2cachesize
    clang++ --version
    shasum -a 256 -c inputs.sha256
    set -x
    clang++ "${flags[@]}" -mcpu=apple-m4 -DFOLDA_VDSP -S experiments/pipeline/portable.cpp -o native.s
    clang++ -mcpu=apple-m4 -dynamiclib native.s -framework Accelerate -o native.so
    otool -L native.so
else
    for i in {1..90}; do test -s cpus && break; sleep 1; done
    taskset -pc "$(cat cpus)" $$
    lscpu
    command -v perf && perf stat -e cycles,instructions true || true
    source ./toolchain.sh
    py="$suite/baseline-python/bin/python"
    prefix=$(realpath ../blas)
    export LD_LIBRARY_PATH="$prefix/lib:$LD_LIBRARY_PATH"
    sha256sum -c inputs.sha256
    sha256sum "$prefix/lib/libopenblas.so"
    grep -qw sme /proc/cpuinfo
    set -x
    "$CXX" "${flags[@]}" -I"$prefix/include" -march=armv9-a+sve2 -S experiments/pipeline/portable.cpp -o native.s
    "$CXX" -pthread -march=armv9-a+sve2 -shared native.s -L"$prefix/lib" -lopenblas -o native.so
    "$CXX" -O3 -fPIC -shared experiments/pipeline/counters.cpp -o events.so
    ldd native.so
fi
set -u
"$py" -V
"$py" -B -m unittest discover -s compiler -p test_pipeline.py
seeds=(16001 16033 16057 16091 16127)
if [[ ${FOLDA_TIGHT:-0} == 1 ]]; then seeds=(16217 16249 16273 16301 16333); fi
for seed in "${seeds[@]}"; do
    "$py" -B experiments/pipeline/run.py "$seed"
done
if [[ $(uname) == Darwin ]]; then
    shasum -a 256 raw/* native.s native.so > all.sha256
else
    sha256sum raw/* native.s native.so > all.sha256
fi
date
echo complete
