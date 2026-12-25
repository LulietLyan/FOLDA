#!/bin/bash
# Standalone benchmark. Must run without other benchmarks on this host.
set -euo pipefail
umask 077
mkdir bench
exec >bench/log 2>&1
date
shasum -a 256 -c model.sha256
shasum -a 256 -c binaries.sha256
set -x
# The GGML thread count and Accelerate ceiling are reported together.
for round in 1 2; do
    order="1 4"
    if [[ $round == 2 ]]; then order="4 1"; fi
    for t in $order; do
        export VECLIB_MAXIMUM_THREADS=$t OMP_NUM_THREADS=$t
        args=(-m qwen3-4b-f32.gguf -ngl 0 -dev none -nkvo 1 -nopo 1 -ctk f32 -ctv f32 -fa off
              -t "$t" -b 512 -ub 512 -r 3 -o jsonl)
        for phase in pp tg; do
            prefix="bench/$round-$t-$phase"
            if [[ $phase == pp ]]; then
                test_args=(-p 128,512 -n 0 -d 0)
            else
                test_args=(-p 0 -n 16 -d 128,512)
            fi
            /usr/bin/time -l build/bin/llama-bench "${args[@]}" "${test_args[@]}" >"$prefix.jsonl" 2>"$prefix.log"
            test "$(wc -l <"$prefix.jsonl")" -eq 2
        done
    done
done
date
echo complete
