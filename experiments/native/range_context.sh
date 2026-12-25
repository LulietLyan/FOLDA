#!/usr/bin/env bash
# Run after phase_build.sh in a fresh fixture. Restore the uninstrumented source.
set -euo pipefail
if [[ $# != 1 && ( $# != 2 || ${2:-} != --select-only ) ]]; then
    echo "usage: range_context.sh SWEEP [--select-only]" >&2
    exit 2
fi
umask 077
export PATH=/opt/homebrew/bin:$PATH
mkdir survey
exec >survey/job.log 2>&1
"$PYTHON" -B experiments/native/range_export.py "$1" survey
src=llama-src/src/audit_native.cpp
cp "$src" survey/original.cpp
trap 'cp survey/original.cpp "$src"' EXIT
"$PYTHON" -B experiments/native/range_context.py survey instrument
cmake --build build --parallel 4 --target llama
clang++ -O3 -std=c++17 -ffp-contract=off -fno-fast-math -DFOLDA_SURVEY \
    -Illama-src/include -Illama-src/ggml/include experiments/native/phase.cpp -Lbuild/bin \
    -lllama -lggml-base -Wl,-rpath,"$PWD/build/bin" -o survey/replay
shasum -a 256 build/bin/libllama.dylib survey/replay experiments/native/{phase.cpp,range_context.py} \
    "$src" llama-src/src/schedules.inc survey/policy.json qwen3-4b-f32.gguf 128.ids 512.ids >survey/manifest
OMP_NUM_THREADS=4 survey/replay >survey/runtime.log 2>&1
grep '^SAMPLE ' survey/runtime.log >survey/trace
cp survey/original.cpp "$src"
trap - EXIT
bash experiments/native/range_eval.sh "$1" survey "${2:-}"
