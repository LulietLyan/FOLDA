#!/usr/bin/env bash
set -euo pipefail
umask 077
py=$1
phase=$2
mkdir raw
{ date -u; sw_vers; sysctl machdep.cpu.brand_string hw.memsize; clang++ --version; "$py" -V; "$py" -c 'import torch;print(torch.__version__,torch.__config__.parallel_info())'; } >raw/device.txt
shasum -a 256 *.py *.cpp *.sh folda/*.* >raw/source.sha256
set -x
clang++ -O3 -std=c++20 -mcpu=apple-m4 -mllvm -prefetch-distance=0 -Wall -Werror -I. -S bridge.cpp -o bridge.s
gzip -c bridge.s >raw/bridge.s.gz
clang++ -mcpu=apple-m4 -dynamiclib bridge.s -framework Accelerate -o bridge.dylib
case $phase in
    screen) seeds="127 331 659" ;;
    verify) seeds="211 463 907 1187 1367" ;;
    flow) seeds="223 431 761 1087 1423" ;;
    pilot) seeds="1613 1901 2099" ;;
    holdout) seeds="2621 2819 3011 3203 3529" ;;
    ablate) seeds="4021 4211 4421 4621 4861" ;;
    *) exit 2 ;;
esac
export VECLIB_MAXIMUM_THREADS=4
for s in $seeds; do "$py" -Bu bench.py "$phase" "$s"; done
shasum -a 256 raw/* >all.sha256
