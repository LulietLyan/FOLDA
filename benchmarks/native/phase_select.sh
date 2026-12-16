#!/usr/bin/env bash
# Same isolated deployment as phase_build.sh. No reads from timed runs.
set -euo pipefail
umask 077
export PATH=/opt/homebrew/bin:$PATH
mkdir selection
exec >selection/job.log 2>&1
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PYTHON" -B benchmarks/native/phase_price.py
shasum -a 256 selection/{prices,policy}.json compiler/folda/group_schedule.py \
    benchmarks/pipeline/inject.py benchmarks/native/phase{.cpp,_price.py,_group.py} \
    llama-src/src/schedules.inc >selection/manifest
cmake --build build --parallel 4 --target llama
clang++ -O3 -std=c++17 -ffp-contract=off -fno-fast-math -DFOLDA_SELECTION \
    -Illama-src/include -Illama-src/ggml/include benchmarks/native/phase.cpp -Lbuild/bin \
    -lllama -lggml-base -Wl,-rpath,"$PWD/build/bin" -o selected
shasum -a 256 build/bin/{libllama,libggml-blas,libggml-cpu}.dylib selected >>selection/manifest
export OMP_NUM_THREADS=4
{ sysctl vm.swapusage; vm_stat |grep -E 'Swap(ins|outs)'; } >selection/before
./selected >selection/run.log 2>&1
{ sysctl vm.swapusage; vm_stat |grep -E 'Swap(ins|outs)'; } >selection/after
grep -E '^(AUDIT |FOLDA prefill )' selection/run.log >selection/markers
