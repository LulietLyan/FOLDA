#!/usr/bin/env bash
# Usage from an empty directory on M4: bash .../pipeline/model.sh BASELINE
# BASELINE is the audited run directory from benchmarks/deployment.
set -euo pipefail
umask 077
export PATH=/opt/homebrew/bin:$PATH
repo=$(cd "$(dirname "$0")/../.." && pwd)
base=$(cd "${1:?absolute directory with upstream build, model and inputs}" && pwd)
py=${PYTHON:-python3}
test ! -e integration
test ! -e raw
export VECLIB_MAXIMUM_THREADS=4 OMP_NUM_THREADS=4
for f in llama-src build qwen3-4b-f32.gguf requests.json 128.ids 512.ids; do
    test -e "$base/$f"
    ln -s "$base/$f" "$f"
done
shasum -a 256 -c "$base/model.sha256"
cp "$repo/benchmarks/deployment/serve.py" .
mkdir inputs
clang++ -O3 -std=c++17 -Illama-src/include -Illama-src/ggml/include \
    "$repo/benchmarks/pipeline/capture.cpp" -Lbuild/bin -lllama -lggml-base \
    -Wl,-rpath,"$PWD/build/bin" -o capture
./capture > capture.log 2>&1
shasum -a 256 inputs/* > inputs.sha256
mkdir -p compiler benchmarks
cp -R "$repo/compiler/folda" "$repo/compiler/arm_cpu" "$repo/compiler/test_pipeline.py" compiler/
cp -R "$repo/benchmarks/wave" "$repo/benchmarks/pipeline" benchmarks/
PYTHON="$py" FOLDA_TIGHT=0 bash benchmarks/pipeline/run.sh
mkdir integration
cp -R "$base/llama-src/." integration/llama-src/
# Fresh unmodified build first. The archive was checked before extracting BASELINE.
sed '/llama-src.tgz/d' "$repo/benchmarks/deployment/build.sh" > integration/fresh.sh
(cd integration && bash fresh.sh)
"$py" -B benchmarks/pipeline/inject.py integration/llama-src "${FOLDA_PLAN:-raw/16001.json}"
(
    cd integration
    cmake --build build --parallel 4 --target llama-server >patch.log 2>&1
    "$py" -B ../benchmarks/pipeline/save_asm.py
    for f in 128.ids 512.ids qwen3-4b-f32.gguf requests.json; do ln -s "../$f" .; done
    mkdir profile
    clang++ -O3 -std=c++17 -Illama-src/include -Illama-src/ggml/include \
        "$repo/benchmarks/deployment/profile.cpp" -Lbuild/bin -lllama -lggml-base \
        -Wl,-rpath,"$PWD/build/bin" -o trace
    mkdir ../checks
    for mode in joint wave sync128; do
        mkdir "../checks/$mode"
        for n in 128 512; do
            FOLDA_PIPELINE=$mode ./trace 4 "$n" 0 > "../checks/$mode/$n.log" 2>&1
            cp profile/4-"$n"* "../checks/$mode/"
        done
    done
)
"$py" -B benchmarks/pipeline/requests.py > http.log 2>&1
mkdir m496
(cd m496 && ln -s ../inputs . && cp ../inputs.sha256 . && ln -s ../compiler . && ln -s ../benchmarks . &&
    PYTHON="$py" FOLDA_TIGHT=1 bash benchmarks/pipeline/run.sh)
