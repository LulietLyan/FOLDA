#!/usr/bin/env bash
set -euo pipefail
umask 077
py=$1
mkdir raw
export VECLIB_MAXIMUM_THREADS=4
{ date -u; sw_vers; sysctl machdep.cpu.brand_string hw.memsize hw.ncpu hw.perflevel0.l2cachesize hw.pagesize; clang++ --version; "$py" -V; "$py" -c 'import torch;print(torch.__version__)'; } >raw/device.txt
shasum -a 256 protocol.md *.py *.cpp *.sh folda/*.* >raw/source.sha256
set -x
clang++ -O3 -std=c++20 -mcpu=apple-m4 -mllvm -prefetch-distance=0 -Wall -Werror -I. -S bridge.cpp -o bridge.s
gzip -c bridge.s >raw/bridge.s.gz
clang++ -mcpu=apple-m4 -dynamiclib bridge.s -framework Accelerate -o bridge.dylib
set +x
seeds=$("$py" -B cases.py "$2")
# Avoid recording command lines, paths or other users' process details.
sample() {
    ps -A -o pid=,pcpu= | awk -v omit="$1" -v t="$(date -u +%s)" '
      $1!=omit {sum+=$2; if ($2>top) top=$2}
      END {print t,omit,top+0,sum+0}' >>raw/load.txt
}
for s in $seeds; do
    idle=0
    for attempt in {1..60}; do
        sample 0
        if tail -1 raw/load.txt | awk '$3 < 70 {exit 0} {exit 1}'; then idle=$((idle+1)); else idle=0; fi
        if ((idle >= 3)); then break; fi
        sleep 3
    done
    "$py" -Bu bench.py "$2" "$s" &
    worker=$!
    while kill -0 "$worker" 2>/dev/null; do
        sample "$worker"
        sleep 1
    done
    wait "$worker"
done
shasum -a 256 raw/* >all.sha256
