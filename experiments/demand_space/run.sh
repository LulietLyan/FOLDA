#!/usr/bin/env bash
set -euo pipefail
umask 077
mkdir raw
py=${PYTHON:-python3}
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
date
uname -smr
"$py" -V
if [[ $(uname) == Darwin ]]; then
    sw_vers
    sysctl hw.model hw.memsize machdep.cpu.brand_string
fi
seeds='17207 17231 17257 17299 17321'
for seed in $seeds; do
    "$py" -B experiments/demand_space/run.py "$seed"
done
shasum -a 256 raw/* compiler/folda/*.py experiments/demand_space/run.py > run.sha256
date
echo complete
