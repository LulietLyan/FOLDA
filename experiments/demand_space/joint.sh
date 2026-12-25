#!/usr/bin/env bash
# On the cluster copy this file as donau.sh and use experiments/submit.sh.
set -euo pipefail
umask 077
ulimit -c 0
dir=joint-run
mkdir "$dir"
exec > "$dir/job.log" 2>&1
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/compiler:$PWD/experiments/paper:$PWD/experiments/kernelbench"
flags=(-O3 -std=c++17 -ffp-contract=off -fno-strict-aliasing)
args=(--folder "$dir" --asimd "$dir/asimd.so")
preload=()
if [[ $(uname -s) == Darwin ]]; then
    sw_vers
    sysctl hw.memsize hw.ncpu machdep.cpu.brand_string
    py=${PYTHON:-python3}
    cxx=${CXX:-clang++}
    flags+=(-dynamiclib)
    args+=(--tag single-thread-accelerate-v2)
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
    LD_DEBUG=bindings LD_PRELOAD="$lib" "$py" -B - <<'PY' 2>&1 | awk '/binding file.*libtorch_cpu.*matmul.so/' > "$dir/bindings.log"
import torch
torch.set_num_threads(1)
for dtype in (torch.float32,torch.float64):
    x = torch.ones(128,4096,dtype=dtype)
    assert (x @ x[:2].t()).min().item()==4096 and x.mv(x[0]).min().item()==4096
PY
    for symbol in dgemm_ dgemv_ sgemm_ sgemv_; do grep -w "$symbol" "$dir/bindings.log"; done
    cxx="$CXX"
    preload=(env LD_PRELOAD="$lib")
    flags+=(-fPIC -shared)
    args+=(--tag single-thread-openblas-0.3.34)
    "$cxx" "${flags[@]}" -DFOLDA_SVE -march=armv8-a+sve compiler/folda/readout_vector.cpp -o "$dir/sve.so"
    args+=(--sve "$dir/sve.so")
fi
"$cxx" --version
"$py" -V
"$cxx" "${flags[@]}" -march=armv8-a+simd compiler/folda/readout_vector.cpp -o "$dir/asimd.so"
# Query optional features with baseline code.
if "$py" -B -c 'import ctypes,sys; sys.exit(not ctypes.CDLL(sys.argv[1]).folda_has_za64())' "$dir/asimd.so"; then
    "$cxx" "${flags[@]}" -march=armv8-a+sme2+sme-f64f64 -DFOLDA_DYNAMIC_ZA \
        compiler/folda/readout_blocked.cpp -o "$dir/za.so"
    args+=(--streaming "$dir/za.so")
fi
for study in joint_check joint_profile joint joint_proof; do
    ${preload[@]+"${preload[@]}"} "$py" -Bu "experiments/demand_space/$study.py" "${args[@]}"
done
shasum -a 256 compiler/folda/{physical_cost,readout_joint,demand,demand_groups,demand_space}.py \
    compiler/folda/readout_{blocked,vector}.cpp experiments/demand_space/joint*.py \
    "$dir"/{profile.json,proof.jsonl,runs/*.json,*.so} > "$dir/manifest.sha256"
