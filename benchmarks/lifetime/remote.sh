#!/usr/bin/env bash
set -euo pipefail
base=$(cd "$(dirname "$0")" && pwd)
out=$1
py=$2
[[ "$py" =~ ^/[-a-zA-Z0-9_./]+$ ]]
mkdir -p "$(dirname "$out")"
mkdir "$out"
mkdir -p "$out/src/folda"
cp "$base"/*.cpp "$base"/*.sh "$base"/*.py "$out/src/"
cp "$base"/../../compiler/folda/{lifetime.py,matrix.h} "$out/src/folda/"
dir=$(ssh -o ConnectTimeout=8 mac 'umask 077; mktemp -d "$HOME/GroupMeeting/gqa.XXXXXX"')
echo "$dir" >"$out/remote.txt"
tar -C "$out/src" -cf - . | ssh mac "cd '$dir' && tar -xf -"
ssh mac "cd '$dir'; nohup bash -c 'bash run.sh $py; touch finished' </dev/null >run.log 2>&1 &"
bash "$base/../gqa/collect.sh" "$out"
