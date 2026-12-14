#!/usr/bin/env bash
set -euo pipefail
umask 077
py=$1
mkdir raw
export VECLIB_MAXIMUM_THREADS=4
{ date -u; sw_vers; sysctl machdep.cpu.brand_string hw.memsize; clang++ --version; "$py" -V; "$py" -c 'import torch;print(torch.__version__)'; } >raw/device.txt
shasum -a 256 *.py *.cpp *.sh folda/*.* >raw/source.sha256
set -x
clang++ -O3 -std=c++20 -mcpu=apple-m4 -mllvm -prefetch-distance=0 -Wall -Werror -I. -S bridge.cpp -o bridge.s
gzip -c bridge.s >raw/bridge.s.gz
clang++ -mcpu=apple-m4 -dynamiclib bridge.s -framework Accelerate -o bridge.dylib
for s in 701 1031 1231 1543 1853; do "$py" -Bu bench.py "$s"; done
shasum -a 256 raw/* >all.sha256
