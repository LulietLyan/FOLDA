#!/usr/bin/env bash
set -euo pipefail
umask 077
py=$1
flags=(-Icompiler)
export FOLDA_BARRIER=0
export FOLDA_FRONTIER=0
grid=SEEDS
if [[ ${2:-} == vdsp || ${2:-} == holdout ]]; then
    flags+=(-DFOLDA_VDSP)
    export FOLDA_BARRIER=1
fi
if [[ ${2:-} == holdout ]]; then grid=HOLDOUT_SEEDS; fi
if [[ ${2:-} == frontier ]]; then
    flags+=(-DFOLDA_VDSP)
    export FOLDA_FRONTIER=1
    grid=FRONTIER_SEEDS
fi
if [[ ${2:-} == pull ]]; then
    flags+=(-DFOLDA_VDSP)
    export FOLDA_FRONTIER=pull
    grid=PULL_SEEDS
fi
export VECLIB_MAXIMUM_THREADS=2 OMP_NUM_THREADS=1
mkdir raw
date -u
sw_vers
sysctl machdep.cpu.brand_string hw.ncpu hw.memsize hw.pagesize hw.cachelinesize \
       hw.perflevel0.l2cachesize hw.perflevel1.l2cachesize hw.optional.arm.FEAT_SME2
clang++ --version
"$py" -V
shasum -a 256 benchmarks/wave/* compiler/*/* compiler/test_wave.py > raw/source.sha256
set -x
clang++ -std=c++17 -mcpu=apple-m4 -O3 -ffp-contract=off -fno-math-errno -Wall -Werror \
    "${flags[@]}" -S benchmarks/wave/portable.cpp -o portable.s
clang++ -mcpu=apple-m4 -dynamiclib portable.s -framework Accelerate -o portable.dylib
otool -L portable.dylib
set +x
"$py" -B -m unittest discover -s compiler -p 'test_wave.py'
"$py" -B benchmarks/wave/portable.py . 0
seeds=$("$py" -B -c "from benchmarks.wave.portable import $grid; print(*$grid)")
for seed in $seeds; do
    "$py" -B benchmarks/wave/portable.py . "$seed" &
    pid=$!
    while kill -0 "$pid" 2>/dev/null; do
        ps -A -o pid=,pcpu= | awk -v omit="$pid" -v timestamp="$(date -u +%s)" \
            '$1!=omit {sum+=$2; if ($2>top) top=$2} END {print timestamp,omit,top+0,sum+0}' >>raw/load.txt
        sleep 1
    done
    wait "$pid"
done
shasum -a 256 raw/* portable.s portable.dylib > all.sha256
date -u
