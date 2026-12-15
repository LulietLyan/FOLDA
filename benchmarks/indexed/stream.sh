#!/bin/bash
set -euo pipefail
umask 077
exec >job.log 2>&1
mkdir raw
until grep -qx complete ../mainM4/job.log; do sleep 3; done
date
sw_vers
sysctl hw.model machdep.cpu.brand_string hw.perflevel0.l2cachesize hw.perflevel1.l2cachesize hw.memsize hw.cachelinesize
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
py=${PYTHON:-python3}
"$py" -V
clang++ --version
tr -d '\r' < data.sha256 | shasum -c -
tr -d '\r' < fresh.sha256 | shasum -c -
set -x
time clang++ -mcpu=apple-m4 -O3 -std=c++17 -fPIC -ffp-contract=off -fno-math-errno -S kernel.cpp -o kernel.s
time clang++ -mcpu=apple-m4 -dynamiclib kernel.s -framework Accelerate -o kernel.so
shasum -a 256 *.py *.cpp *.sh kernel.s kernel.so > records.sha256
time "$py" -Bu stream.py
date
echo complete
