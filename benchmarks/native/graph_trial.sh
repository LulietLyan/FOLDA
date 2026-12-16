#!/usr/bin/env bash
# Use the calibration binary and model from graph/. New Linux allocation via Donau.
set -euo pipefail
umask 077
mkdir trial
exec >trial/job.log 2>&1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
if [[ $(uname) == Darwin ]]; then
    py=${PYTHON:-python3}
    sw_vers
    sysctl machdep.cpu.brand_string hw.ncpu hw.memsize
else
    for i in {1..90}; do test -s cpus && break; sleep 1; done
    taskset -pc "$(cat cpus)" $$
    source ./toolchain.sh
    py="$suite/baseline-python/bin/python"
    lscpu
    cpu=$(cut -d, -f1 cpus | cut -d- -f1)
    cat /sys/devices/system/cpu/cpu"$cpu"/cpufreq/scaling_governor || true
fi
shasum -a 256 -c graph/manifest
shasum -a 256 compiler/folda/{graph_plan,demand_space}.py benchmarks/native/graph_trial.py \
    graph/model.json > trial/manifest
"$py" -Bu benchmarks/native/graph_trial.py
