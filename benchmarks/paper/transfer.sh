#!/usr/bin/env bash
set -eo pipefail
umask 077
ulimit -c 0
exec > job.log 2>&1
date
mkdir transfer
uname -smr
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
if [[ $(uname) == Darwin ]]; then
    sw_vers
    sysctl hw.model hw.memsize machdep.cpu.brand_string
    py=${PYTHON:-python3}
else
    for i in {1..90}; do test -s cpus && break; sleep 1; done
    test -s cpus
    cpu=$(cut -d, -f1 cpus | cut -d- -f1)
    [[ $cpu =~ ^[0-9]+$ ]]
    taskset -pc "$cpu" $$
    lscpu
    source ./toolchain.sh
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
if [[ $(uname) == Darwin ]]; then
    "$py" -Bu benchmarks/paper/transfer.py
else
    LD_PRELOAD="$lib" "$py" -Bu benchmarks/paper/transfer.py
fi
shasum -a 256 compiler/folda/*.py benchmarks/paper/{measure,protocol,transfer,transfer_cases}.py \
    benchmarks/paper/transfer.sh transfer/*.json > transfer.sha256
date
echo done
