#!/usr/bin/env bash
set -eo pipefail
umask 077
ulimit -c 0
exec > job.log 2>&1
date
study=${STUDY:-transfer}
[[ "$study" == transfer || "$study" == standalone || "$study" == projection ]]
mkdir "$study"
uname -smr
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [[ $(uname) == Darwin ]]; then
    sw_vers
    sysctl hw.model hw.memsize machdep.cpu.brand_string hw.perflevel0.l1dcachesize hw.perflevel0.l2cachesize hw.optional.arm.FEAT_SME2
    clang++ --version
    sysctl vm.swapusage
    py=${PYTHON:-python3}
else
    for i in {1..90}; do test -s cpus && break; sleep 1; done
    test -s cpus
    cpu=$(cut -d, -f1 cpus | cut -d- -f1)
    [[ $cpu =~ ^[0-9]+$ ]]
    taskset -pc "$cpu" $$
    lscpu
    source ./toolchain.sh
    "$CXX" --version
    cat /sys/devices/system/cpu/cpu"$cpu"/cpufreq/scaling_governor || true
    grep -E 'MemTotal|MemAvailable' /proc/meminfo
    readlink -f ../blas/lib/libopenblas.so
    py="$suite/baseline-python/bin/python"
    (cd .. && sha256sum -c lib.sha256)
    lib=$(realpath ../matmul.so)
    LD_DEBUG=bindings LD_PRELOAD="$lib" "$py" -B - <<'PY' 2>&1 | awk '/binding file.*libtorch_cpu.*matmul.so/' > bindings.log
import torch
torch.set_num_threads(1)
for dtype in (torch.float32,torch.float64):
    x = torch.ones(128,4096,dtype=dtype)
    assert (x @ x[:2].t()).min().item()==4096 and x.mv(x[0]).min().item()==4096
PY
    for symbol in dgemm_ dgemv_ sgemm_ sgemv_; do grep -w "$symbol" bindings.log; done
fi
set -u
"$py" -V
if [[ "$study" != transfer ]]; then
    if [[ $(uname) == Darwin ]]; then
        otool -L "$("$py" -c 'import torch,os; print(os.path.dirname(torch.__file__))')/lib/libtorch_cpu.dylib" | grep Accelerate
    else
        export LD_PRELOAD="$lib"
    fi
    "$py" -B - <<'PY'
from time import perf_counter_ns
import torch
torch.set_num_threads(1)
x = torch.ones(2**25)
y = x.clone()
for i in range(8):
    t = perf_counter_ns()
    y.copy_(x)
    print("copy_ns", perf_counter_ns()-t)
PY
    for seed in 19417 19447 19469 19489 19501; do
        "$py" -Bu experiments/paper/standalone.py "$seed" "$study"
    done
    unset LD_PRELOAD
elif [[ $(uname) == Darwin ]]; then
    "$py" -Bu experiments/paper/transfer.py
else
    LD_PRELOAD="$lib" "$py" -Bu experiments/paper/transfer.py
fi
shasum -a 256 compiler/folda/*.py experiments/paper/{measure,protocol,transfer,transfer_cases,standalone}.py \
    experiments/paper/transfer.sh "$study"/*.json > "$study".sha256
date
echo done
