#!/usr/bin/env bash
set -eo pipefail
umask 077
exec > job.log 2>&1
export TORCHINDUCTOR_COMPILE_THREADS=1 TORCHINDUCTOR_CACHE_DIR="$PWD/cache"
export TORCH_LOGS=output_code TORCH_LOGS_OUT="$PWD/trace.log"
if [[ $(uname) != Darwin ]]; then
    source ./toolchain.sh
    export CPATH="$build_tools/openmp/include"
    export LIBRARY_PATH="$build_tools/openmp/lib"
    export LD_LIBRARY_PATH="$build_tools/openmp/lib:$LD_LIBRARY_PATH"
else
    export CXX=clang++
    for prefix in /opt/homebrew/opt/libomp /usr/local/opt/libomp; do
        if [[ -f "$prefix/include/omp.h" ]]; then
            export OMP_PREFIX="$prefix" CPATH="$prefix/include" LIBRARY_PATH="$prefix/lib"
        fi
    done
fi
sed -e 's/-S bridge.cpp/-S control.cpp/' -e '/^for seed/,$d' run.sh > build.sh
source ./build.sh
"$py" -u control.py 2> compiler.log
find cache -type f \( -name '*.cpp' -o -name '*.py' \) > sources.txt
tar -czf generated.tgz -T sources.txt
date
echo complete
