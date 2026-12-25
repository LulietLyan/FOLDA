#!/usr/bin/env python3
"""Qwen3-8B FP16 batched decode for PyTorch eager and torch.compile."""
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
MODE = sys.argv[2]
RESUME = Path(sys.argv[3]) if len(sys.argv) > 3 else None
LENGTHS = (128, 512)
BATCHES = (1, 2, 4, 8, 16)
GEN = 64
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
def prepare_dynamic(model, ids):
    out = model(input_ids=ids, use_cache=True)
    return out.past_key_values, out.logits[:, -1:].argmax(dim=-1)


@torch.inference_mode()
def step_dynamic(model, past, token, steps):
    for _ in range(steps):
        out = model(input_ids=token, past_key_values=past, use_cache=True)
        past = out.past_key_values
        token = out.logits[:, -1:].argmax(dim=-1)
    return token


@torch.inference_mode()
def prepare_static(model, ids, max_len):
    cache = StaticCache(config=model.config, max_cache_len=max_len)
    length = ids.shape[1]
    position = torch.arange(length, dtype=torch.long)
    out = model(
        input_ids=ids,
        past_key_values=cache,
        use_cache=True,
        cache_position=position,
    )
    return cache, out.logits[:, -1:].argmax(dim=-1), length


@torch.inference_mode()
def step_static(model, cache, token, start, steps):
    for offset in range(steps):
        position = torch.tensor([start + offset], dtype=torch.long)
        out = model(
            input_ids=token,
            past_key_values=cache,
            use_cache=True,
            cache_position=position,
        )
        token = out.logits[:, -1:].argmax(dim=-1)
    return token


def timed_decode(model, ids, static):
    def once():
        if static:
            cache, token, length = prepare_static(model, ids, ids.shape[1] + GEN)
            start = time.perf_counter()
            step_static(model, cache, token, length, GEN)
            return time.perf_counter() - start
        past, token = prepare_dynamic(model, ids)
        start = time.perf_counter()
        step_dynamic(model, past, token, GEN)
        return time.perf_counter() - start

    for _ in range(WARM):
        once()
    return [once() for _ in range(ROUNDS)]


def main():
    torch.set_num_threads(4)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float16, local_files_only=True
    ).to("cpu").eval()
    static = MODE == "compile"
    compile_s = None
    if MODE == "compile":
        # Ten static (length, batch) shapes exceed the default Dynamo limit of 8.
        torch._dynamo.config.recompile_limit = 64
        start = time.perf_counter()
        model.compile(dynamic=False)
        for length in LENGTHS:
            for batch in BATCHES:
                ids = ids_for(length, batch)
                cache, token, seen = prepare_static(model, ids, length + 1)
                step_static(model, cache, token, seen, 1)
        compile_s = time.perf_counter() - start
        print("compile_s", compile_s, flush=True)
    elif MODE != "eager":
        raise SystemExit("mode must be eager or compile")

    rows = []
    done = set()
    if RESUME is not None and RESUME.exists():
        previous = json.loads(RESUME.read_text())
        for row in previous.get("rows", []):
            rows.append(row)
            done.add((int(row["length"]), int(row["batch"])))
            print(json.dumps({
                "resume": True,
                "length": row["length"],
                "batch": row["batch"],
                "decode_tok_s": row["decode_tok_s"],
            }), flush=True)
    for length in LENGTHS:
        for batch in BATCHES:
            if (length, batch) in done:
                continue
            ids = ids_for(length, batch)
            samples = timed_decode(model, ids, static)
            median_s = statistics.median(samples)
            row = {
                "method": f"pytorch-{MODE}",
                "length": length,
                "batch": batch,
                "gen": GEN,
                "decode_ms": median_s * 1000.0,
                "decode_tok_s": batch * GEN / median_s,
                "decode_seq_tok_s": GEN / median_s,
                "decode_samples_s": samples,
            }
            rows.append(row)
            print(json.dumps({k: row[k] for k in row if k != "decode_samples_s"}), flush=True)
            if RESUME is not None:
                RESUME.write_text(json.dumps({
                    "method": f"pytorch-{MODE}",
                    "rows": rows,
                }, indent=2) + "\n")
    OUT.write_text(json.dumps({
        "method": f"pytorch-{MODE}",
        "dtype": "float16",
        "threads": torch.get_num_threads(),
        "warm": WARM,
        "rounds": ROUNDS,
        "compile_s": compile_s,
        "recompile_limit": None if MODE != "compile" else torch._dynamo.config.recompile_limit,
        "timer": "decode excludes prefill",
        "throughput": "aggregate tokens across the batch",
        "rows": rows,
    }, indent=2) + "\n")
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
