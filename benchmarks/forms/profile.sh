#!/usr/bin/env bash
set -eo pipefail
umask 077
exec > job.log 2>&1
for attempt in {1..90}; do
    [[ -s cpus ]] && break
    sleep 1
done
taskset -pc "$(cat cpus)" $$
hostname
date -Is
uname -smr
head -5 /etc/os-release
lscpu
grep -m 1 -A 9 '^processor' /proc/cpuinfo
getconf PAGESIZE
grep allowed_list /proc/self/status
cat /proc/sys/kernel/perf_event_paranoid
perf version
gcc --version | head -1
if command -v g++; then g++ --version | head -1; fi
source ./toolchain.sh
set -u
cpu=$(python3 -c 'import os; print(min(os.sched_getaffinity(0)))')
root=/sys/devices/system/cpu/cpu$cpu
for file in "$root"/regs/identification/midr_el1 "$root"/cpufreq/{scaling_governor,scaling_cur_freq}; do
    if [[ -r "$file" ]]; then echo "$file $(cat "$file")"; fi
done
for cache in "$root"/cache/index*; do
    paste -d ' ' "$cache"/{level,type,size,coherency_line_size,shared_cpu_list}
done
ls /sys/bus/event_source/devices
perf list --details > events.txt 2>&1 || perf list > events.txt
sha256sum ../blas/lib/libopenblas.so
grep OPENBLAS_VERSION ../blas/include/openblas_config.h
grep -qw sme /proc/cpuinfo && grep -qw sve /proc/cpuinfo || exit 2
taskset -pc "$cpu" $$
set -x
"$CXX" -O3 -std=c++17 -march=armv9-a+sme+sve2 -ffp-contract=off -S profile.cpp -o profile.s
"$CXX" -march=armv9-a+sme+sve2 profile.s -o profile
./profile
for group in cycles,instructions L1-dcache-loads,L1-dcache-load-misses dTLB-loads,dTLB-load-misses cache-references,cache-misses stalled-cycles-backend; do
    perf stat -e "$group" true || true
done
sha256sum profile.cpp donau.sh events.txt profile.s profile > records.sha256
