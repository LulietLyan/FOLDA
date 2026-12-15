#!/bin/bash
set -euo pipefail
umask 077
mkdir profile
exec >profile/log 2>&1
date
set -x
clang++ -O3 -mcpu=apple-m4 -std=c++17 -Illama-src/include -Illama-src/ggml/include -S profile.cpp -o profile/profile.s
clang++ -mcpu=apple-m4 profile/profile.s -Lbuild/bin -lllama -lggml-base -Wl,-rpath,@executable_path/../build/bin -o profile/trace
otool -L profile/trace
for n in 128 512; do
    for t in 4; do
        export VECLIB_MAXIMUM_THREADS=$t OMP_NUM_THREADS=$t
        /usr/bin/time -l profile/trace "$t" "$n" 3 >"profile/$t-$n.log" 2>&1
    done
done
date
echo complete
