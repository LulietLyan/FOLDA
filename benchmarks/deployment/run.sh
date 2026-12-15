#!/bin/bash
# Run in a new directory containing a checked-out build, frozen Qwen data and the input files.
set -euo pipefail
umask 077
exec >run.log 2>&1
export PATH=/opt/homebrew/bin:$PATH
py=${PYTHON:-python3}
export PYTHONPATH="$PWD/mac-converter"
export HF_HUB_OFFLINE=1 VECLIB_MAXIMUM_THREADS=4 OMP_NUM_THREADS=4
date
df -h .
sysctl hw.memsize hw.model machdep.cpu.brand_string hw.perflevel0.physicalcpu hw.perflevel1.physicalcpu
sw_vers
"$py" -V
"$py" -B - <<'PY'
import importlib.metadata, json, pathlib,shutil
for name in ("transformers","numpy","torch","safetensors","tokenizers","pyyaml"):
    print(name,importlib.metadata.version(name))
p=pathlib.Path("qwen")
source=json.loads((p/"source.json").read_text())
assert source["revision"]=="1cfa9a7208912126459214e8b04321603b3df60c"
assert json.loads((p/"model.safetensors.index.json").read_text())["metadata"]["total_size"]==8044936192
if not pathlib.Path("qwen3-4b-f32.gguf").exists():
    assert shutil.disk_usage(".").free>18_000_000_000
PY
shasum -a 256 *.py *.cpp *.sh *.ids requests.json > run.sha256
if ! test -e model.sha256; then
    time "$py" -B llama-src/convert_hf_to_gguf.py qwen --outfile qwen3-4b.tmp.gguf --outtype f32 >convert.log 2>&1
    mv qwen3-4b.tmp.gguf qwen3-4b-f32.gguf
    shasum -a 256 qwen3-4b-f32.gguf >model.sha256
fi
df -h .
time "$py" -B weights.py
for step in bench server profile reference upstream; do
    echo "begin $step"
    date
    case "$step" in
        bench) time bash bench.sh ;;
        server) time "$py" -Bu serve.py >serve.log 2>&1 ;;
        profile) time bash profile.sh ;;
        reference) time "$py" -Bu reference.py >reference.log 2>&1 ;;
        upstream) time "$py" -Bu upstream.py >upstream.log 2>&1 ;;
    esac
    date
done
echo complete
