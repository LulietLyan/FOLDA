#!/usr/bin/env bash
# One allocated CPU for both timing series. See benchmarks/wave/submit.sh.
set -eo pipefail
umask 077
exec > job.log 2>&1
date
for i in {1..90}; do test -s cpus && break; sleep 1; done
test -s cpus
cpu=$(cut -d, -f1 cpus | cut -d- -f1)
[[ $cpu =~ ^[0-9]+$ ]]
taskset -pc "$cpu" $$
uname -smr
lscpu
command -v perf && perf stat -e cycles,instructions true || true
source ./toolchain.sh
export PYTHON="$suite/baseline-python/bin/python"
export LD_LIBRARY_PATH="$(realpath ../blas/lib):${LD_LIBRARY_PATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
set -u
sha256sum ../blas/lib/libopenblas.so
"$PYTHON" -B -m unittest discover -s compiler -p 'test_demand_space.py'
"$PYTHON" -B -m unittest discover -s benchmarks/demand_space -p 'test_*.py'
"$PYTHON" -B - <<'PY'
import os, torch
torch.set_num_threads(1)
print("affinity", os.sched_getaffinity(0))
assert len(os.sched_getaffinity(0)) == 1
x = torch.ones(128,4096,dtype=torch.double)
_ = x @ x[:2].t(), x.mv(x[0])
print(torch.__config__.parallel_info())
print(sorted({row.split()[-1] for row in open("/proc/self/maps")
              if any(t in row for t in ("libtorch_cpu", "libblas", "openblas", "libblis"))}))
PY
for mode in base vectors; do
    mkdir "$mode"
    (
        cd "$mode"
        ln -s ../compiler .
        ln -s ../benchmarks .
        if [[ $mode == base ]]; then
            bash benchmarks/demand_space/run.sh
        else
            bash benchmarks/demand_space/run.sh vectors
        fi
        sha256sum -c run.sha256
        "$PYTHON" -B benchmarks/demand_space/report.py public raw
    )
done
sha256sum donau.sh compiler/folda/*.py benchmarks/demand_space/*.{py,sh} \
    {base,vectors}/{run.sha256,raw/*.json,public/*.csv} > all.sha256
date
echo done
