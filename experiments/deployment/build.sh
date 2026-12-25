#!/bin/bash
set -euo pipefail
umask 077
exec >build.log 2>&1
export PATH=/opt/homebrew/bin:$PATH
date
sw_vers
sysctl hw.model machdep.cpu.brand_string hw.memsize hw.cachelinesize hw.perflevel0.physicalcpu hw.perflevel1.physicalcpu hw.perflevel0.l2cachesize hw.perflevel1.l2cachesize
cmake --version
clang++ --version
echo '07192b9ee60e6ec97a545945faa436f10ef6839e5d36351b764f740ee31b16b1  llama-src.tgz' | shasum -a 256 -c -
mkdir -p llama-src
tar -xzf llama-src.tgz --strip-components 1 -C llama-src
set -x
time cmake -G Ninja -S llama-src -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
    -DGGML_METAL=OFF -DGGML_ACCELERATE=ON -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=Apple \
    -DGGML_OPENMP=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TOOLS=ON
time cmake --build build --parallel 5 --target llama-bench llama-server
otool -L build/bin/libggml-blas.dylib
shasum -a 256 build/bin/llama-bench build/bin/llama-server build/bin/*.dylib >binaries.sha256
build/bin/llama-bench --help >bench-help.txt 2>&1
build/bin/llama-server --help >server-help.txt 2>&1
echo complete
