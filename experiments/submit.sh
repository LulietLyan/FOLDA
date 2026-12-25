#!/usr/bin/env bash
set -euo pipefail
umask 077
test -s toolchain.sh
test -s donau.sh
test ! -e id
test ! -e cpus
test ! -e job.log
if [[ -f openblas-0.3.34.tar.gz ]]; then
    resource=cpu=8,mem=6GB
else
    test -s ../blas/lib/libopenblas.so
    if [[ ${FOLDA_TEAM:-2} == 4 ]]; then
        resource=cpu=4,mem=6GB
    else
        resource=cpu=2,mem=4GB
    fi
fi
chmod 700 donau.sh
queue=()
if [[ -n "${DONAU_QUEUE:-}" ]]; then queue=(-q "$DONAU_QUEUE"); fi
reply=$(dsub -s "$PWD/donau.sh" "${queue[@]}" -R "$resource" -nn 1 -N 1 \
    -a 'numa[count=1,distribution=pack]' -n folda -T 1800 --cwd "$PWD" -o "$PWD/scheduler.log")
echo "$reply"
job=$(sed -n 's/.*<\([0-9]*\)>.*/\1/p' <<< "$reply")
test -n "$job"
echo "$job" > id
while true; do
    djob -ll "$job" > allocation.log
    cpuset=$(awk '/allocAffinity/ {found=1} found && $1 ~ /^cn[0-9]+$/ && $3=="0/1" {print $4; exit}' allocation.log)
    if [[ -n "$cpuset" ]]; then
        grep -Eq '^[0-9,-]+$' <<< "$cpuset"
        echo "$cpuset" > cpus
        break
    fi
    if grep -Eq 'state[[:space:]]+(FAILED|CANCELLED|SUCCEEDED)' allocation.log; then exit 1; fi
    sleep 2
done
