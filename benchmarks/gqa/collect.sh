#!/usr/bin/env bash
# Reconnect to a detached run without restarting the measurement.
set -euo pipefail
out=${1:?output directory}
dir=$(cat "$out/remote.txt")
[[ "$dir" =~ ^/[-a-zA-Z0-9_./]+/GroupMeeting/gqa\.[a-zA-Z0-9]+$ ]]
while true; do
    status=$(ssh -o ConnectTimeout=8 mac "cd '$dir' && if test -s all.sha256 && test -f finished; then echo done; elif test -f finished; then echo failed; else echo running; fi")
    [[ $status == running ]] || break
    sleep 15
done
ssh mac "cd '$dir' && cat run.log" >"$out/log"
if [[ $status == failed ]]; then tail "$out/log"; exit 1; fi
ssh mac "cd '$dir' && tar -czf - raw all.sha256" | tar -C "$out" -xzmf -
(cd "$out" && sha256sum --quiet -c all.sha256)
