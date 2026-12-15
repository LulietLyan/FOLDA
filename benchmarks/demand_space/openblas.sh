#!/usr/bin/env bash
# Independent vector-plan replication with a process-local BLAS selection.
set -eo pipefail
umask 077
ulimit -c 0
exec > job.log 2>&1
date
for i in {1..90}; do test -s cpus && break; sleep 1; done
test -s cpus
cpu=$(cut -d, -f1 cpus | cut -d- -f1)
[[ $cpu =~ ^[0-9]+$ ]]
taskset -pc "$cpu" $$
uname -smr
lscpu
source ./toolchain.sh
export BASE_PY="$suite/baseline-python/bin/python"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export BLAS_LIB=$(realpath ../matmul.so)
export FOLDA_FIXTURES="$PWD/synthetic"
set -u
(cd .. && sha256sum -c lib.sha256)
test -s synthetic/fixtures.csv
"$CXX" -O3 -fPIC -shared benchmarks/pipeline/counters.cpp -o events.so
cat > with-blas <<'END'
#!/usr/bin/env bash
export LD_PRELOAD="$BLAS_LIB"
exec "$BASE_PY" "$@"
END
chmod 700 with-blas
for profile in explicit wheel; do
    export PYTHON="$BASE_PY"
    pattern=libopenblasp-.*3.29.so
    if [[ $profile == explicit ]]; then
        export PYTHON="$PWD/with-blas"
        pattern=matmul.so
    fi
    LD_DEBUG=bindings "$PYTHON" -B - <<'PY' 2>&1 | awk '/binding file.*libtorch_cpu.*(gemm|gemv|dot)/ || /Error|Traceback/' > "$profile.bindings"
import torch
torch.set_num_threads(1)
for dtype in (torch.float32,torch.float64):
    x = torch.ones(128,4096,dtype=dtype)
    assert (x @ x[:2].t()).min().item()==4096 and x.mv(x[0]).min().item()==4096
PY
    for symbol in dgemm_ dgemv_ sgemm_; do
        grep -E "$pattern.*$symbol" "$profile.bindings"
    done
    mkdir "$profile"
    (
        cd "$profile"
        ln -s ../compiler .
        ln -s ../benchmarks .
        bash benchmarks/demand_space/run.sh vectors
        sha256sum -c run.sha256
        "$BASE_PY" -B benchmarks/demand_space/report.py public raw
    )
    "$PYTHON" -B benchmarks/demand_space/events.py > "$profile.csv"
done
sha256sum donau.sh compiler/folda/*.py benchmarks/demand_space/*.{py,sh} \
    benchmarks/pipeline/counters.cpp events.so *.bindings *.csv synthetic/fixtures.csv \
    {wheel,explicit}/{run.sha256,raw/*.json,public/*.csv} > all.sha256
date
echo done
