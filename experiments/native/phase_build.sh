#!/usr/bin/env bash
# Fresh Mac work directory, first argument is the existing deployment fixture.
set -euo pipefail
umask 077
export PATH=/opt/homebrew/bin:$PATH
base=$(cd "$1" && pwd)
mkdir audit
exec >audit/build.log 2>&1
test ! -e llama-src
cp -RH "$base/llama-src" .
for file in 128.ids 512.ids qwen3-4b-f32.gguf; do ln -s "$base/$file" .; done
python3 -B experiments/native/phase_build.py llama-src
cmake -G Ninja -S llama-src -B build -DCMAKE_BUILD_TYPE=Release \
    -DGGML_METAL=OFF -DGGML_ACCELERATE=ON -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=Apple \
    -DGGML_OPENMP=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=OFF
cmake --build build --parallel 5 --target llama
otool -L build/bin/libggml-blas.dylib > audit/blas
grep -q 'Accelerate' audit/blas
for variant in library scalar native; do
    nm -u build/src/CMakeFiles/llama.dir/audit_"$variant".cpp.o > audit/"$variant".deps
done
grep -q 'folda_mm' audit/native.deps
if grep -Eiq 'cblas|vdsp|vvexpf' audit/native.deps; then exit 1; fi
grep -q 'cblas_sgemm' audit/scalar.deps
grep -q 'vvexpf' audit/library.deps
shasum -a 256 qwen3-4b-f32.gguf 128.ids 512.ids compiler/folda/{gemm*,row_queue.h} \
    experiments/pipeline/{inject.py,ggml.cpp,portable.cpp} experiments/native/{phase_build.py,schedules.json} \
    llama-src/src/schedules.inc build/bin/{libllama,libggml-blas,libggml-cpu}.dylib >audit/manifest
echo ready
