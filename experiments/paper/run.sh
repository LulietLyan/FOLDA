#!/usr/bin/env bash
# Fresh root with compiler/, experiments/, inputs/ and inputs.sha256.
set -euo pipefail
umask 077
py=${PYTHON:-python3}
mkdir raw
date
sw_vers
clang++ --version
sysctl hw.model hw.memsize machdep.cpu.brand_string hw.optional.arm.FEAT_SME2
"$py" -V
"$py" -c 'import torch;print(torch.__version__,torch.__config__.show())'
export PYTHONHASHSEED=0 CXX=clang++ TORCHINDUCTOR_COMPILE_THREADS=1
export TORCHINDUCTOR_CACHE_DIR="$PWD/cache"
export OMP_PREFIX=${OMP_PREFIX:-/opt/homebrew/opt/libomp}
export CPATH="$OMP_PREFIX/include" LIBRARY_PATH="$OMP_PREFIX/lib"
export TORCH_LOGS=output_code TORCH_LOGS_OUT="$PWD/inductor.log"
shasum -a 256 -c inputs.sha256
clang++ -O3 -std=c++20 -mcpu=apple-m4 -mllvm -prefetch-distance=0 -Icompiler \
    -S experiments/paper/bridge.cpp -o bridge.s
clang++ -mcpu=apple-m4 -dynamiclib bridge.s -framework Accelerate -o bridge.dylib
otool -L bridge.dylib
for suite in ${SUITES:-readouts gqa}; do
    threads=1
    if [[ $suite == gqa ]]; then threads=4; fi
    export VECLIB_MAXIMUM_THREADS=$threads OMP_NUM_THREADS=$threads
    for seed in 19417 19447 19469 19489 19501; do
        "$py" -Bu experiments/paper/measure.py "$suite" "$seed" 2>>compiler.log
    done
done
shasum -a 256 compiler/folda/*.{py,h} experiments/paper/{bridge.cpp,gqa.py} \
   experiments/paper/{measure.py,protocol.py,run.sh} raw/*.json bridge.s bridge.dylib > run.sha256
date
echo done
