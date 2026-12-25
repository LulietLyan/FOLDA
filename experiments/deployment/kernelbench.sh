#!/bin/bash
# Rebuild all 37 Level 2 matrix tasks using the repository protocol.
set -euo pipefail
umask 077
kb=${1:?KernelBench checkout}
base=${2:?FOLDA checkout}
out=${3:?empty output directory}
mkdir "$out"
exec >"$out"/job.log 2>&1
date
sw_vers
sysctl hw.model hw.memsize machdep.cpu.brand_string
git -C "$kb" rev-parse HEAD
python3 -V
clang++ --version
time bash "$base"/experiments/kernelbench/run.sh "$kb" "$out/main" dense
time bash "$base"/experiments/kernelbench/run.sh "$kb" "$out/conv" conv >"$out/conv.log" 2>&1
date
echo complete
