#!/usr/bin/env bash
set -euo pipefail
umask 077
mkdir repeat
cd repeat
mkdir selection
for k in 128.ids 512.ids qwen3-4b-f32.gguf; do ln -s ../"$k" .; done
cp ../selection/{prices.json,policy.json,manifest} selection/
{ sysctl vm.swapusage; vm_stat |grep -E 'Swap(ins|outs)'; } >selection/before
OMP_NUM_THREADS=4 ../selected >selection/run.log 2>&1
{ sysctl vm.swapusage; vm_stat |grep -E 'Swap(ins|outs)'; } >selection/after
grep -E '^(AUDIT |FOLDA prefill )' selection/run.log >selection/markers
