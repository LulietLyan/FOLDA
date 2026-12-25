#!/usr/bin/env bash
# Fresh diagnostic build from phase_build.sh, then run here with the sweep directory.
set -eu -o pipefail
export PATH=/opt/homebrew/bin:$PATH
umask 077
mkdir range_eval
exec >range_eval/job.log 2>&1
"$PYTHON" -B experiments/native/range_export.py "$1"
if [[ $# -ge 2 ]]; then
    "$PYTHON" -B experiments/native/range_context.py "$2"
fi
cmake --build build --parallel 4 --target llama
if [[ ${3:-} == --select-only ]]; then
    exit 0
fi
clang++ -O3 -std=c++17 -ffp-contract=off -fno-fast-math -DFOLDA_RANGE -Irange_eval \
    -Illama-src/include -Illama-src/ggml/include experiments/native/phase.cpp -Lbuild/bin \
    -lllama -lggml-base -Wl,-rpath,"$PWD/build/bin" -o replay
shasum -a 256 build/bin/{libllama,libggml-blas,libggml-cpu}.dylib replay experiments/native/phase.cpp \
    experiments/pipeline/inject.py llama-src/src/schedules.inc range_eval/policy.json \
    qwen3-4b-f32.gguf 128.ids 512.ids >range_eval/manifest
{ sysctl vm.swapusage; vm_stat |grep -E 'Swap(ins|outs)'; } >range_eval/before
OMP_NUM_THREADS=4 ./replay >range_eval/runtime.log 2>&1
{ sysctl vm.swapusage; vm_stat |grep -E 'Swap(ins|outs)'; } >range_eval/after
grep -E '^(AUDIT |FOLDA prefill )' range_eval/runtime.log >range_eval/markers
