#!/usr/bin/env bash
# Reuse the original native binary, calibration and inputs.
set -eo pipefail
umask 077
stage=holdout
args=()
if [[ ${2:-} == --repeat ]]; then
    stage=repeat
    args=(--repeat)
    test ! -e sweep/repeat109.json
else
    test ! -e sweep/holdout.json
fi
exec >sweep/"$stage".log 2>&1
if [[ $(uname) == Darwin ]]; then
    py=$PYTHON
else
    allocation=${1:-holdout}
    for i in {1..90}; do test -s "$allocation/cpus" && break; sleep 1; done
    taskset -pc "$(cat "$allocation/cpus")" $$
    test "$(env -u OMP_NUM_THREADS nproc)" = 4
    source ./toolchain.sh
    py="$suite/baseline-python/bin/python"
    lscpu
fi
set -u
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
shasum -a 256 inputs/*.bin sweep/{training.json,native.so} compiler/folda/row_layout.py \
    experiments/native/{transfer_policy.py,transfer.py,transfer_holdout.py} >sweep/"$stage".sha256
"$py" -Bu experiments/native/transfer_holdout.py "${args[@]}"
