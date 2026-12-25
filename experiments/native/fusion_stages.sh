#!/usr/bin/env bash
set -euo pipefail
umask 077
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
mkdir -p fusion
mode=${1:-run}
unset VECLIB_MAXIMUM_THREADS OMP_NUM_THREADS OPENBLAS_NUM_THREADS
py=${PYTHON:-python3}
export PYTHONPATH=compiler
if [ "$mode" = probe ]; then
  "$py" -Bu experiments/native/fusion_stages.py fusion/native.so fusion/blocks-fp16-stages-probe.jsonl fusion/blocks-fp16.jsonl probe
else
  "$py" -Bu experiments/native/fusion_stages.py fusion/native.so fusion/blocks-fp16-stages.jsonl fusion/blocks-fp16.jsonl run
fi
