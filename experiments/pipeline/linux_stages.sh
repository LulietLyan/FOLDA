#!/usr/bin/env bash
# Donau driver from a fresh child directory named 128 or 512. Use the same
# four allocated cores for all three variants for this prompt length.
set -eo pipefail
umask 077
exec > run.log 2>&1
ulimit -c 0
n=$(basename "$PWD")
[[ "$n" == 128 || "$n" == 512 ]]
root=$(realpath ..)
for i in {1..90}; do test -s cpus && break; sleep 1; done
taskset -pc "$(cat cpus)" $$
test "$(nproc)" = 4
lscpu
free -h
date
source ../toolchain.sh
set -u
export LD_LIBRARY_PATH="$(realpath ../../blas/lib):$LD_LIBRARY_PATH"
export FOLDA_MODEL="$root/capacity/8b-f32.gguf" FOLDA_TIMEOUT=900
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
unset FOLDA_PIPELINE FOLDA_TRACE
py="$suite/baseline-python/bin/python"
echo "01f5502d6ca14ff194699e1a4d939c513178080e5f1f6b5f75081bbf29564383  $FOLDA_MODEL" | sha256sum -c -
modes=(upstream joint sync128)
if [[ $n == 512 ]]; then modes=(sync128 joint upstream); fi
for mode in "${modes[@]}"; do
    date
    dir=integration
    if [[ $mode == upstream ]]; then
        unset FOLDA_PIPELINE
        dir=original
    else
        export FOLDA_PIPELINE=$mode
    fi
    mkdir -p "$n-$mode/profile"
    cd "$n-$mode"
    ln -s "$root/$dir/build" build
    ln -s "$root/$n.ids" .
    "$py" -B - "$n" <<'PY'
from pathlib import Path
import json,sys
n = int(sys.argv[1])
rows = json.loads(Path("../../requests.json").read_text())
selected = [r for r in rows if r["n"]==n and 0<=r["request"]<=4]
assert sorted(r["request"] for r in selected)==list(range(5))
Path("requests.json").write_text(json.dumps(selected))
PY
    echo "$n $mode"
    "$py" -Bu "$root/experiments/deployment/serve.py"
    "$root/$dir/trace" 4 "$n" 2 >trace.log 2>&1
    cd ..
done
free -h
date
echo done
