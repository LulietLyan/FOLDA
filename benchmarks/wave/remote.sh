#!/usr/bin/env bash
set -euo pipefail
base=$(cd "$(dirname "$0")" && pwd)
out=$1
phase=$2
py=$3
[[ "$py" =~ ^/[-a-zA-Z0-9_./]+$ && "$phase" =~ ^(screen|verify|revisit|address|period|pressure)$ ]]
mkdir -p "$(dirname "$out")"
mkdir "$out"
mkdir -p "$out/src/folda"
cp "$base"/*.cpp "$base"/*.sh "$base"/*.py "$out/src/"
cp "$base/protocol.md" "$out/src/"
cp "$base/../gqa/bridge.cpp" "$out/src/gqa.cpp"
cp "$base/../gqa/bench.py" "$out/src/gqa.py"
cp "$base"/../../compiler/folda/{wave.py,row_graph.py,row_graph.h,lifetime.py,placement.py,placement.h,intervals.py,intervals.h,attention.h,matrix.h} "$out/src/folda/"
dir=$(ssh -o ConnectTimeout=8 mac 'umask 077; mktemp -d "$HOME/GroupMeeting/gqa.XXXXXX"')
echo "$dir" >"$out/remote.txt"
tar -C "$out/src" -cf - . | ssh mac "cd '$dir' && tar -xf -"
ssh mac "cd '$dir'; nohup bash -c 'bash run.sh $py $phase; touch finished' </dev/null >run.log 2>&1 &"
bash "$base/../gqa/collect.sh" "$out"
