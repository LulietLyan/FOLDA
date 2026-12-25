#!/usr/bin/env python3
"""Measure FOLDA compiled prefill latency for identical batched prompts."""
from __future__ import annotations

import gc
import json
import statistics
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "compiler"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

LIB = Path(sys.argv[1])
OUT = Path(sys.argv[2])
# infer_qwen3_folda_prefill reads library and output paths from argv at import.
sys.argv = [sys.argv[0], str(LIB), str(OUT)]
from folda.arena import Device
from folda.price import gemm_model
from infer_qwen3_folda_prefill import (
    MODEL,
    ROUNDS,
    WARM,
    WORKERS,
    compile_length,
    folda_prefill,
)

LENGTHS = (128, 512)
BATCHES = (1, 2, 4, 8, 16)
PARTIAL = OUT.with_suffix(".partial.json")


def median_time(fn):
    for _ in range(WARM):
        fn()
    samples = []
    for _ in range(ROUNDS):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    return samples


def load_rows():
    rows = []
    done = set()
    if PARTIAL.exists():
        previous = json.loads(PARTIAL.read_text())
        for row in previous.get("rows", []):
            rows.append(row)
            done.add((int(row["length"]), int(row["batch"])))
            print(json.dumps({
                "resume": True,
                "length": row["length"],
                "batch": row["batch"],
                "prefill_tok_s": row["prefill_tok_s"],
            }), flush=True)
    return rows, done


def save_partial(rows):
    PARTIAL.write_text(json.dumps({
        "method": "folda-compiled",
        "rows": rows,
    }, indent=2) + "\n")


def main():
    torch.set_num_threads(4)
    device = Device(LIB, workers=WORKERS)
    price = gemm_model(tile=device.tile, workers=device.workers, composed=True)
    rows, done = load_rows()
    for length in LENGTHS:
        pending = [batch for batch in BATCHES if (length, batch) not in done]
        if not pending:
            continue
        model = AutoModelForCausalLM.from_pretrained(
            MODEL, dtype=torch.float16, local_files_only=True, low_cpu_mem_usage=True
        ).eval()
        packed = compile_length(model, device, price, length)
        logits = folda_prefill(model, packed)
        argmax = int(logits[-1].argmax())
        if argmax != packed["hf_argmax"] or not bool(torch.isfinite(logits).all()):
            raise SystemExit(f"prefill check failed at length {length}")
        print(json.dumps({
            "length": length,
            "compile_s": packed["compile_s"],
            "match": True,
        }), flush=True)
        for batch in pending:
            def once(batch=batch, model=model, packed=packed):
                for _ in range(batch):
                    folda_prefill(model, packed)

            samples = median_time(once)
            median_s = statistics.median(samples)
            row = {
                "method": "folda-compiled",
                "length": length,
                "batch": batch,
                "prefill_ms": median_s * 1000.0,
                "prefill_tok_s": batch * length / median_s,
                "prefill_samples_s": samples,
                "compile_s": packed["compile_s"],
                "protocol": "identical prompts; compiled single-sequence prefill repeated once per sequence",
            }
            rows.append(row)
            done.add((length, batch))
            save_partial(rows)
            print(json.dumps({k: row[k] for k in row if k != "prefill_samples_s"}), flush=True)
        del model, packed
        gc.collect()
    missing = [
        (length, batch)
        for length in LENGTHS
        for batch in BATCHES
        if (length, batch) not in done
    ]
    if missing:
        raise SystemExit(f"incomplete batched prefill: {missing}")
    OUT.write_text(json.dumps({
        "method": "folda-compiled",
        "dtype": "float16",
        "workers": WORKERS,
        "threads": torch.get_num_threads(),
        "warm": WARM,
        "rounds": ROUNDS,
        "timer": "batched prefill latency",
        "rows": rows,
    }, indent=2) + "\n")
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
