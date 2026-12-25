#!/usr/bin/env bash
# Arguments: sweep directory, WikiText requests.json, full|compact.
# For deployment only: sweep directory, comma-separated lengths, deploy.
set -eo pipefail
umask 077
ulimit -c 0
export PATH=/opt/homebrew/bin:$PATH
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
if [[ $(uname) == Darwin ]]; then
    py=$PYTHON
    cxx=clang++
    suffix=dylib
else
    for i in {1..90}; do test -s app-cpus && break; sleep 1; done
    taskset -pc "$(cat app-cpus)" $$
    test "$(nproc)" = 4
    source ./toolchain.sh
    export LD_LIBRARY_PATH="$(realpath ../blas/lib):$LD_LIBRARY_PATH"
    py="$suite/baseline-python/bin/python"
    cxx=$CXX
    suffix=so
    free -h
fi
set -u
test ! -e engine/samples.csv
time "$py" -B experiments/native/transfer_export.py "$1" "$3" "$2"
time cmake --build build --parallel 4 --target llama
nm -u build/src/CMakeFiles/llama.dir/ggml.cpp.o >engine/native.deps
grep -q folda_rectangle engine/native.deps
if grep -Eiq 'cblas|vdsp|vvexpf|accelerate' engine/native.deps; then exit 1; fi
if [[ $3 == deploy ]]; then exit 0; fi
"$cxx" -std=c++17 -O3 -ffp-contract=off -fno-fast-math -Iengine -Illama-src/include -Illama-src/ggml/include \
    experiments/native/transfer_model.cpp -Lbuild/bin -lllama -lggml-base -Wl,-rpath,"$PWD/build/bin" -o engine/replay
shasum -a 256 model.gguf engine/*.ids experiments/native/transfer_model.cpp engine/replay engine/modes.inc \
    llama-src/src/{ggml.cpp,portable.cpp,schedules.inc,folda/gemm.cpp,folda/gemm_sme.cpp} \
    build/bin/{libllama,libggml-cpu,libggml-blas}."$suffix" >engine/manifest
if [[ $suffix == dylib ]]; then
    otool -L build/bin/libggml-blas.dylib >engine/blas
    grep -q Accelerate engine/blas
    vm_stat >engine/before
    ./engine/replay 1 4 engine/samples.csv 128 157 311 512 2>engine/runtime.log
    ./engine/replay 16 2 engine/requests.csv 128 512 2>engine/requests.log
    vm_stat >engine/after
    vm_stat >engine/check-before
    ./engine/replay 16 4 engine/recheck.csv 128 512 2>engine/check.log
    vm_stat >engine/check-after
else
    ldd build/bin/libggml-blas.so >engine/blas
    grep -q "$(realpath ../blas/lib)/libopenblas" engine/blas
    LD_DEBUG=bindings LD_BIND_NOW=1 ./engine/replay 1 2 engine/samples.csv 157 2>engine/runtime.log
    grep cblas_sgemm engine/runtime.log | grep libggml-blas | grep libopenblas >engine/bindings
fi
echo done
