#!/usr/bin/env bash
# Inside a Donau allocation. The current directory is a child of the BLAS build.
set -eo pipefail
umask 077
ulimit -c 0
source ./toolchain.sh
set -u
base=$PWD
blas=$(realpath ../blas)
export LD_LIBRARY_PATH="$blas/lib:$LD_LIBRARY_PATH"
py="$suite/baseline-python/bin/python"
(cd .. && sha256sum -c lib.sha256)
echo '07192b9ee60e6ec97a545945faa436f10ef6839e5d36351b764f740ee31b16b1  capacity/llama-src.tgz' | sha256sum -c -
"$CXX" --version
cmake --version
for variant in original integration; do
    mkdir -p "$variant"/llama-src
    cd "$variant"
    if [[ ! -e llama-src/src/llama-graph.cpp ]]; then
        tar -xzf ../capacity/llama-src.tgz --strip-components=1 -C llama-src
        if [[ $variant == integration ]]; then
            "$py" -B ../benchmarks/pipeline/inject.py llama-src ../results/pipeline/frozen.json
        fi
    fi
    cmake -G Ninja -S llama-src -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
        -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16 -DGGML_BLAS=ON \
        -DGGML_BLAS_VENDOR=OpenBLAS -DBLAS_INCLUDE_DIRS="$blas/include" \
        -DBLAS_LIBRARIES="$blas/lib/libopenblas.so" -DFOLDA_PRIVATE_BLAS="$blas/lib/libopenblas.a" \
        -DGGML_OPENMP=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF \
        -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TOOLS=ON
    cmake --build build --parallel 12 --target llama-server
    ldd build/bin/libggml-blas.so | grep "$blas/lib/libopenblas"
    if [[ $variant == integration ]]; then
        nm build/bin/libllama.so | grep ' t cblas_sgemm$'
        sha256sum llama-src/src/schedules.inc
    fi
    "$CXX" -O3 -std=c++17 -Illama-src/include -Illama-src/ggml/include \
        ../benchmarks/deployment/profile.cpp -Lbuild/bin -lllama -lggml-base \
        -Wl,-rpath,"$PWD/build/bin" -o trace
    sha256sum trace build/bin/llama-server build/bin/*.so
    cd "$base"
done
echo done
