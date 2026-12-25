#!/usr/bin/env bash
# Donau job. Reconstruct the exact GGUF locally, after the source digests pass.
set -eo pipefail
umask 077
ulimit -c 0
source ./toolchain.sh
set -u
py="$suite/baseline-python/bin/python"
export LD_LIBRARY_PATH="$(realpath ../blas/lib):$LD_LIBRARY_PATH"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
date
for variant in original integration; do
    (
        cd "$variant"
        "$CXX" -O3 -std=c++17 -Illama-src/include -Illama-src/ggml/include \
            ../experiments/deployment/profile.cpp -Lbuild/bin -lllama -lggml-base \
            -Wl,-rpath,"$PWD/build/bin" -o trace
        LD_BIND_NOW=1 LD_DEBUG=bindings build/bin/llama-server --version >version 2>bindings.log
        grep 'binding file.*libggml-blas.*libopenblas.*cblas_sgemm' bindings.log
        if [[ $variant == integration ]]; then
            nm build/bin/libllama.so | grep ' t cblas_sgemm$'
        fi
        sha256sum trace
    )
done
if [[ -f capacity/8b-f32.gguf ]]; then
    echo "01f5502d6ca14ff194699e1a4d939c513178080e5f1f6b5f75081bbf29564383  capacity/8b-f32.gguf" | sha256sum -c -
elif [[ -f capacity/model-00002-of-00005.safetensors && -f capacity/delivered ]]; then
    "$py" -B experiments/deployment/scale.py restore capacity
fi
date
echo done
