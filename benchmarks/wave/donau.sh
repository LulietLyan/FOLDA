#!/usr/bin/env bash
set -eo pipefail
umask 077
exec > job.log 2>&1
hostname
date -Is
for attempt in {1..90}; do
    if [[ -s cpus ]]; then break; fi
    sleep 1
done
taskset -pc "$(cat cpus)" $$
grep allowed_list /proc/self/status
uname -smr
lscpu
getconf PAGESIZE
cat /proc/sys/kernel/perf_event_paranoid
perf stat -e cycles,instructions true || true
for cache in /sys/devices/system/cpu/cpu0/cache/index*; do
    paste -d ' ' "$cache"/{level,type,size,coherency_line_size,shared_cpu_list}
done
source ./toolchain.sh
set -u
py="$suite/baseline-python/bin/python"
"$py" -V
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if [[ -f openblas-0.3.34.tar.gz ]]; then
    grep -qw sme /proc/cpuinfo
    prefix=$PWD/blas
    mkdir source
    tar -xzf openblas-0.3.34.tar.gz -C source
    cd source
    args=(TARGET=ARMV9SME DYNAMIC_ARCH=0 USE_THREAD=1 USE_OPENMP=0 NUM_THREADS=8
          NO_AFFINITY=1 NOFORTRAN=1 NO_LAPACK=1 BUILD_SINGLE=1 CC="$CC")
    set -x
    make -j"$(env -u OMP_NUM_THREADS nproc)" "${args[@]}" libs netlib shared > ../build.log 2>&1
    make "${args[@]}" PREFIX="$prefix" install >> ../build.log 2>&1
    sha256sum "$prefix"/lib/libopenblas.so
    exit
fi
prefix=$(realpath ../blas)
grep -qw sme /proc/cpuinfo
grep -qw sve2 /proc/cpuinfo
export LD_LIBRARY_PATH="$prefix/lib:$LD_LIBRARY_PATH"
sha256sum "$prefix"/lib/libopenblas.so
flags=(-O3 -std=c++17 -march=armv9-a+sve2 -ffp-contract=off -fno-math-errno
       -pthread -fPIC -Wall -Werror -Icompiler -I"$prefix/include")
set -x
"$CXX" "${flags[@]}" -S benchmarks/wave/portable.cpp -o portable.s
"$CXX" -march=armv9-a+sve2 -pthread -shared portable.s -L"$prefix/lib" -lopenblas -o portable.so
ldd portable.so
mkdir raw
sha256sum benchmarks/wave/* compiler/*/* compiler/test_wave.py donau.sh > raw/source.sha256
"$py" -B -m unittest discover -s compiler -p 'test_wave.py'
"$py" -B benchmarks/wave/portable.py . 0
seeds=$("$py" -B -c 'from benchmarks.wave.portable import SEEDS; print(*SEEDS)')
for seed in $seeds; do
    "$py" -B benchmarks/wave/portable.py . "$seed"
done
sha256sum raw/* portable.s portable.so > all.sha256
date -Is
