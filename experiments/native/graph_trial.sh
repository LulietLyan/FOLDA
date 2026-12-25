#!/usr/bin/env bash
# Use the calibration binary and model from graph/. New Linux allocation via Donau.
set -euo pipefail
umask 077
dir=trial
if [[ ${FOLDA_PRUNE:-0} == 1 ]]; then dir=prune; fi
if [[ ${FOLDA_CONFIRM:-0} == 1 ]]; then dir=confirm; fi
mkdir "$dir"
exec >"$dir/job.log" 2>&1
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
shasum -a 256 compiler/folda/{graph_plan,demand_space}.py experiments/native/graph_trial.py \
    graph/model.json > "$dir/manifest"
shasum -a 256 compiler/folda/graph_bound.py >> "$dir/manifest"
if [[ $dir != trial ]]; then
    shasum -a 256 experiments/native/graph_"$dir".py >> "$dir/manifest"
fi
"$py" -Bu experiments/native/graph_"$dir".py
