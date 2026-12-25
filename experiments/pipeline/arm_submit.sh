#!/usr/bin/env bash
# Run in the Linux experiment root. One allocation per prompt length.
set -euo pipefail
umask 077
: "${DONAU_QUEUE:?set the authorized Donau queue}"
for length in 128 512; do
    (
        mkdir "$length"
        cd "$length"
        cp ../experiments/pipeline/linux_stages.sh donau.sh
        chmod 700 donau.sh
        reply=$(dsub -s "$PWD/donau.sh" -q "$DONAU_QUEUE" -R 'cpu=4,mem=64GB' -nn 1 -N 1 \
            -a 'numa[count=1,distribution=pack]' -n "qwen$length" -T 7200 --cwd "$PWD" -o "$PWD/scheduler.log")
        echo "$reply"
        job=$(sed -n 's/.*<\([0-9]*\)>.*/\1/p' <<< "$reply")
        test -n "$job"
        echo "$job" > id
        while true; do
            djob -ll "$job" > allocation.log
            setlist=$(awk '/allocAffinity/ {found=1} found && $1 ~ /^cn[0-9]+$/ && $3=="0/1" {print $4; exit}' allocation.log)
            if [[ "$setlist" =~ ^[0-9,-]+$ ]]; then
                echo "$setlist" > cpus
                break
            fi
            if grep -Eq 'state[[:space:]]+(FAILED|CANCELLED|SUCCEEDED)' allocation.log; then exit 1; fi
            sleep 2
        done
    )
done
