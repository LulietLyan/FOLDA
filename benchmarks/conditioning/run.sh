#!/usr/bin/env bash
set -eo pipefail
umask 077
exec > job.log 2>&1
mkdir raw
test "$(uname)" = Darwin
date
hostname
sw_vers
sysctl hw.model machdep.cpu.brand_string hw.perflevel0.l2cachesize hw.perflevel1.l2cachesize hw.memsize hw.cachelinesize
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
py=${PYTHON:-python3}
"$py" -V
clang++ --version
set -x
clang++ -mcpu=apple-m4 -O3 -std=c++17 -fPIC -ffp-contract=off -fno-math-errno -S kernel.cpp -o kernel.s
clang++ -mcpu=apple-m4 -dynamiclib kernel.s -framework Accelerate -o kernel.so
otool -L kernel.so
shasum -a 256 *.py *.cpp *.sh kernel.s kernel.so > records.sha256
for seed in 0 2513 2557 2591 2657 2693; do
    ps -A -o %cpu=,comm= | sort -nr | head -6 || true
    "$py" -u screen.py "$seed"
done
date
echo complete
