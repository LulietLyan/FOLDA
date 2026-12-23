#!/usr/bin/env python3
"""Break down Qwen3-8B FP16 inference time on Apple M4."""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import torch
from torch import nn

sys.argv = ["infer_qwen3_fp16.py", sys.argv[1], "results/unused.json", "bench"]
import infer_qwen3_fp16 as inf

SHAPES = (
    ("q_proj", 4096, 4096),
    ("kv_proj", 1024, 4096),
    ("o_proj", 4096, 4096),
    ("gate_up", 12288, 4096),
    ("down", 4096, 12288),
    ("lm_head", 151936, 4096),
)
ROWS = (1, 128, 512)
WORKERS = 4


def median_ms(fn, warm=3, rounds=7):
    for _ in range(warm):
        fn()
    samples = []
    for _ in range(rounds):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(samples)


def gemm_table(lib):
    rows = []
    for name, n, k in SHAPES:
        weight = torch.randn(n, k, dtype=torch.float16)
        linear = nn.Linear(k, n, bias=False, dtype=torch.float16)
        linear.weight.data.copy_(weight)
        packed = inf.FoldaLinear(linear, lib, WORKERS, 512)
        for m in ROWS:
            x = torch.randn(m, k, dtype=torch.float16)
            torch_ms = median_ms(lambda: linear(x))
            folda_ms = median_ms(lambda: packed(x))
            rows.append({
                "name": name, "m": m, "n": n, "k": k,
                "torch_ms": torch_ms, "folda_ms": folda_ms,
                "speedup": torch_ms / folda_ms,
            })
            print(json.dumps(rows[-1]), flush=True)
        packed.release()
    return rows


class Timer:
    def __init__(self):
        self.linear_ms = 0.0
        self.calls = 0

    def wrap(self, module):
        inner = module.forward

        def forward(x, inner=inner):
            start = time.perf_counter()
            out = inner(x)
            self.linear_ms += (time.perf_counter() - start) * 1000.0
            self.calls += 1
            return out

        module.forward = forward


def profile_model(model, length, decode_steps):
    ids = inf.ids_for(length)
    timer = Timer()
    for module in model.modules():
        if isinstance(module, (nn.Linear, inf.FoldaLinear)):
            timer.wrap(module)

    def prefill():
        timer.linear_ms = 0.0
        timer.calls = 0
        with torch.inference_mode():
            return model(input_ids=ids, use_cache=True)

    prefill()
    start = time.perf_counter()
    out = prefill()
    prefill_ms = (time.perf_counter() - start) * 1000.0
    prefill_linear = timer.linear_ms
    prefill_calls = timer.calls

    past = out.past_key_values
    token = out.logits[:, -1:].argmax(dim=-1)
    timer.linear_ms = 0.0
    timer.calls = 0
    start = time.perf_counter()
    with torch.inference_mode():
        for _ in range(decode_steps):
            out = model(input_ids=token, past_key_values=past, use_cache=True)
            past = out.past_key_values
            token = out.logits[:, -1:].argmax(dim=-1)
    decode_ms = (time.perf_counter() - start) * 1000.0
    return {
        "length": length,
        "prefill_ms": prefill_ms,
        "prefill_linear_ms": prefill_linear,
        "prefill_other_ms": prefill_ms - prefill_linear,
        "prefill_linear_calls": prefill_calls,
        "decode_steps": decode_steps,
        "decode_ms": decode_ms,
        "decode_linear_ms": timer.linear_ms,
        "decode_other_ms": decode_ms - timer.linear_ms,
        "decode_linear_calls": timer.calls,
        "decode_ms_per_token": decode_ms / decode_steps,
    }


def main():
    torch.set_num_threads(4)
    lib = inf.Library(Path(sys.argv[1]))
    print("gemm", flush=True)
    gemm = gemm_table(lib)

    print("eager profile", flush=True)
    eager = inf.load_model()
    eager_rows = [profile_model(eager, length, 8) for length in (128, 512)]
    for row in eager_rows:
        print(json.dumps({"method": "eager", **row}), flush=True)
    del eager

    print("folda profile", flush=True)
    model = inf.load_model()
    replaced = inf.replace_linears(model, lib)
    print("replaced", replaced, flush=True)
    folda_rows = [profile_model(model, length, 8) for length in (128, 512)]
    for row in folda_rows:
        print(json.dumps({"method": "folda", **row}), flush=True)

    payload = {"gemm": gemm, "eager": eager_rows, "folda": folda_rows, "workers": WORKERS}
    Path("results/qwen3-fp16-profile.json").write_text(json.dumps(payload, indent=2) + "\n")
    print("wrote results/qwen3-fp16-profile.json", flush=True)


if __name__ == "__main__":
    main()
