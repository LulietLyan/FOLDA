#!/usr/bin/env bash
# Fresh directory, in a Donau allocation on Linux. Rebuild only the generated
# schedule header after device calibration. Both paths use the same backend.
set -eo pipefail
umask 077
mkdir engine
exec >engine/build.log 2>&1
export PATH=/opt/homebrew/bin:$PATH
if [[ $(uname) == Darwin ]]; then
    cp -RH "$1/llama-src" .
    ln -s "$1/qwen3-4b-f32.gguf" model.gguf
    py=$PYTHON
    config=(-DGGML_METAL=OFF -DGGML_ACCELERATE=ON -DGGML_BLAS_VENDOR=Apple)
else
    source ./toolchain.sh
    py="$suite/baseline-python/bin/python"
    blas=$(realpath ../blas)
    export LD_LIBRARY_PATH="$blas/lib:$LD_LIBRARY_PATH"
    (cd .. && sha256sum -c lib.sha256)
    echo '07192b9ee60e6ec97a545945faa436f10ef6839e5d36351b764f740ee31b16b1  capacity/llama-src.tgz' | sha256sum -c -
    mkdir llama-src
    tar xzf capacity/llama-src.tgz --strip-components=1 -C llama-src
    ln -s capacity/8b-f32.gguf model.gguf
    config=(-DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16
        -DGGML_BLAS_VENDOR=OpenBLAS -DBLAS_INCLUDE_DIRS="$blas/include" -DBLAS_LIBRARIES="$blas/lib/libopenblas.so")
fi
set -u
"$py" -B experiments/pipeline/inject.py llama-src experiments/native/schedules.json
echo 'target_compile_definitions(llama PRIVATE FOLDA_COUNT_NODES)' >>llama-src/src/CMakeLists.txt
if [[ $(uname) == Linux ]]; then
    echo '61f794305237e4c0e5f9497ffbf7d8ed433837c7513095b8f11a0df160090e0e  experiments/native/rt/builtins.a' | sha256sum -c -
    echo "target_link_libraries(llama PRIVATE \"$PWD/experiments/native/rt/builtins.a\")" >>llama-src/src/CMakeLists.txt
fi
cmake -G Ninja -S llama-src -B build -DCMAKE_BUILD_TYPE=Release -DFOLDA_NATIVE=ON \
    "${config[@]}" -DGGML_BLAS=ON -DGGML_OPENMP=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_OPENSSL=OFF \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=OFF
time cmake --build build --parallel "${JOBS:-4}" --target llama
echo ready
