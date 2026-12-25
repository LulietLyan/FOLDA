#!/usr/bin/env bash
# Run in a fresh working directory on the Mac.
set -eu
export PATH=/opt/homebrew/bin:$PATH
export OMP_NUM_THREADS=4
umask 077
repo=$(cd "$(dirname "$0")/../.." && pwd)
base=$(cd "$1" && pwd)
test ! -e llama-src
cp -RH "$base/llama-src" .
for f in qwen3-4b-f32.gguf 128.ids 512.ids; do ln -s "$base/$f" .; done
shasum -a 256 qwen3-4b-f32.gguf 128.ids 512.ids > inputs.sha256
python3 -B "$repo/experiments/pipeline/inject.py" llama-src "$repo/experiments/native/schedules.json"
cmake -G Ninja -S llama-src -B build -DCMAKE_BUILD_TYPE=Release \
    -DGGML_METAL=OFF -DGGML_ACCELERATE=OFF -DGGML_BLAS=OFF -DFOLDA_NATIVE=ON \
    -DGGML_OPENMP=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=OFF
cmake --build build --parallel 4 --target llama
otool -L build/bin/*.dylib > linkage
if grep -Ei 'Accelerate|openblas|libblas' linkage; then exit 1; fi
clang++ -O3 -std=c++17 -Illama-src/include -Illama-src/ggml/include \
    "$repo/experiments/deployment/profile.cpp" -Lbuild/bin -lllama -lggml-base \
    -Wl,-rpath,"$PWD/build/bin" -o trace
for mode in upstream sync128 joint; do
    mkdir profile
    for n in 128 512; do
        FOLDA_PIPELINE=$mode ./trace 4 "$n" 1 > "profile/$n.log" 2>&1
    done
    mv profile "$mode"
done
