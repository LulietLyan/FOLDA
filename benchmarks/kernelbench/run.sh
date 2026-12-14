#!/usr/bin/env bash
# Run a pinned suite from an external KernelBench checkout on Apple M4.
set -euo pipefail
repo=$(cd "${1:?path to KernelBench checkout}" && pwd)
out=${2:?path for a new or resumable run}
stage=${3:?conv, dense, pool, matched, verify or peer}
case "$stage" in
    conv|pool) seeds="127 331" ;;
    dense) seeds="127 331 659" ;;
    matched|verify) seeds="211 463 907" ;;
    peer) seeds="151 383 751" ;;
    *) exit 2 ;;
esac
[[ "$(git -C "$repo" rev-parse HEAD)" == 423217d9fda91e0c2d67e4a43bf62f96f6d104f1 ]]
base=$(cd "$(dirname "$0")" && pwd)
if [[ ! -e "$out" ]]; then
    mkdir -p "$out/raw" "$out/tasks"
    cp -R "$base"/../../compiler/{folda,arm_cpu} "$out/"
    cp "$base"/*.py "$base"/catalog.json "$base"/run.sh "$out/"
    cp "$repo"/KernelBench/level2/*.py "$repo"/LICENSE "$out/tasks"
    echo "$stage" >"$out/stage"
    (cd "$out" && shasum -a 256 *.py run.sh stage catalog.json folda/*.* arm_cpu/*.* tasks/* >raw/source.sha256)
fi
cd "$out"
[[ "$(cat stage)" == "$stage" ]]
shasum -a 256 -c raw/source.sha256 >/dev/null
python3 -B - <<'PY'
import hashlib, json, pathlib, torch
for r in json.load(open("catalog.json"))["levels"]["2"]:
    assert hashlib.sha256((pathlib.Path("tasks") / r["file"]).read_bytes()).hexdigest()==r["sha256"]
print(torch.__version__,torch.__config__.show())
PY
for seed in $seeds; do
    if [[ "$stage" == peer ]];then
        TORCHINDUCTOR_CACHE_DIR="$PWD/cache-$seed" TORCHINDUCTOR_COMPILE_THREADS=1 python3 -Bu compare.py "$seed"
    else
        SEED="$seed" python3 -Bu bench.py "$stage" 2
    fi
done
