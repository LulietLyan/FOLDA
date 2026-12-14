#!/usr/bin/env bash
set -euo pipefail
base=$(cd "$(dirname "$0")" && pwd)
out=$1
phase=$2
py=$3
mkdir "$out"
mkdir -p "$out/src/folda"
cp "$base"/*.cpp "$base"/*.sh "$base"/*.py "$out/src/"
cp "$base"/../../compiler/folda/{lifetime.py,placement.py,placement.h,intervals.py,intervals.h,attention.h,matrix.h} "$out/src/folda/"
dir=$(ssh -o ConnectTimeout=8 mac 'umask 077; mktemp -d "$HOME/GroupMeeting/gqa.XXXXXX"')
echo "$dir" >"$out/remote.txt"
tar -C "$out/src" -cf - . | ssh mac "cd '$dir' && tar -xf -"
[[ "$py" =~ ^/[-a-zA-Z0-9_./]+$ && "$phase" =~ ^(screen|verify|flow|pilot|holdout|ablate)$ ]]
ssh mac "cd '$dir'; nohup bash -c 'bash run.sh $py $phase; touch finished' </dev/null >run.log 2>&1 &"
bash "$base/collect.sh" "$out"
