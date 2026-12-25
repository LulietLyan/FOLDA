#!/usr/bin/env python3
"""Qwen3-8B FP16 batched prefill latency for PyTorch eager and torch.compile."""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, StaticCache

MODEL = Path("/Users/ai_group/LiangJM_Workspace/models/Qwen3-8B-fp16")
OUT = Path(sys.argv[1])
MODE = sys.argv[2] if len(sys.argv) > 2 else "eager"
LENGTHS = (128, 512)
BATCHES = (1, 2, 4, 8, 16)
WARM = 2
ROUNDS = 5
SEED = 7619


def ids_for(length, batch):
    row = torch.randint(
        100, 1000, (1, length), dtype=torch.long,
        generator=torch.Generator().manual_seed(SEED + length),
    )
    return row.expand(batch, -1).contiguous()


@torch.inference_mode()
def once_eager(model, ids):
    model(input_ids=ids, use_cache=True)


@torch.inference_mode()
def once_compile(model, ids):
    cache = StaticCache(config=model.config, max_cache_len=ids.shape[1])
    position = torch.arange(ids.shape[1], dtype=torch.long)
    model(
        input_ids=ids,
        past_key_values=cache,
        use_cache=True,
        cache_position=position,
    )


def median_time(fn):
    for _ in range(WARM):
        fn()
    samples = []
    for _ in range(ROUNDS):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    return samples


def main():
    if MODE not in {"eager", "compile"}:
        raise SystemExit("mode must be eager or compile")
    torch.set_num_threads(4)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float16, local_files_only=True
    ).to("cpu").eval()
    step = once_compile if MODE == "compile" else once_eager
    compile_s = None
    if MODE == "compile":
        # Ten static (length, batch) shapes exceed the default Dynamo limit of 8.
        torch._dynamo.config.recompile_limit = 64
        start = time.perf_counter()
        model.compile(dynamic=False)
        for length in LENGTHS:
            for batch in BATCHES:
                step(model, ids_for(length, batch))
        compile_s = time.perf_counter() - start
        print("compile_s", compile_s, flush=True)

    rows = []
    done = set()
    method = "pytorch" if MODE == "eager" else "pytorch-compile"
    partial = OUT.with_suffix(".partial.json")
    if partial.exists():
        previous = json.loads(partial.read_text())
        for row in previous.get("rows", []):
            rows.append(row)
            done.add((int(row["length"]), int(row["batch"])))
            print(json.dumps({
                "resume": True,
                "length": row["length"],
                "batch": row["batch"],
                "prefill_tok_s": row["prefill_tok_s"],
            }), flush=True)
    for length in LENGTHS:
        for batch in BATCHES:
            if (length, batch) in done:
                continue
            ids = ids_for(length, batch)
            samples = median_time(lambda ids=ids: step(model, ids))
            median_s = statistics.median(samples)
            row = {
                "method": method,
                "length": length,
                "batch": batch,
                "prefill_ms": median_s * 1000.0,
                "prefill_tok_s": batch * length / median_s,
                "prefill_samples_s": samples,
            }
            rows.append(row)
            done.add((length, batch))
            print(json.dumps({k: row[k] for k in row if k != "prefill_samples_s"}), flush=True)
            partial.write_text(json.dumps({
                "method": method,
                "rows": rows,
            }, indent=2) + "\n")
    missing = [
        (length, batch)
        for length in LENGTHS
        for batch in BATCHES
        if (length, batch) not in done
    ]
    if missing:
        raise SystemExit(f"incomplete batched prefill: {missing}")
    OUT.write_text(json.dumps({
        "method": method,
        "dtype": "float16",
        "threads": torch.get_num_threads(),
        "warm": WARM,
        "rounds": ROUNDS,
        "compile_s": compile_s,
        "recompile_limit": None if MODE != "compile" else torch._dynamo.config.recompile_limit,
        "timer": "batched prefill latency, cache enabled",
        "rows": rows,
    }, indent=2) + "\n")
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
