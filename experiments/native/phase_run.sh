#!/usr/bin/env bash
set -euo pipefail
umask 077
export OMP_NUM_THREADS=4
test ! -e audit/samples.csv
grep -q '^16125a6e6330d64fb00a8dd26164f86cbbf69a3ae5d385967c4c2fcbc6a3fa67  qwen3-4b-f32.gguf' audit/manifest
clang++ -O3 -std=c++17 -ffp-contract=off -fno-fast-math -Illama-src/include -Illama-src/ggml/include \
    experiments/native/phase.cpp -Lbuild/bin -lllama -lggml-base -Wl,-rpath,"$PWD/build/bin" -o phase
shasum -a 256 experiments/native/phase.cpp phase >>audit/manifest
{ sw_vers; sysctl machdep.cpu.brand_string hw.memsize; clang++ --version|head -1; } >audit/device
{ sysctl vm.swapusage; vm_stat |grep -E 'Swap(ins|outs)'; } >audit/before
./phase >audit/run.log 2>&1
{ sysctl vm.swapusage; vm_stat |grep -E 'Swap(ins|outs)'; } >audit/after
grep -E '^(AUDIT |FOLDA prefill )' audit/run.log >audit/markers
