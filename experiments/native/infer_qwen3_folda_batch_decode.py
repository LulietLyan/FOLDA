#!/usr/bin/env python3
"""Qwen3-8B FP16 batched decode using FOLDA-compiled decoder operators."""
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
from folda.arena import Device
from folda.graph_plan import compile_graph
from folda.grouped import trace_graph
from folda.price import gemm_model
from infer_qwen3_folda_decode import compile_prefill, hf_generate, load_model, run_prefill
from infer_qwen3_folda_prefill import Head, drop_parameters, ids_for
from qwen3_folda_decode_layers import (
    BatchedDecodeLayer,
    decode_mask,
    decode_slot,
    replicate_cache,
)

LIB = Path(sys.argv[1])
OUT = Path(sys.argv[2])
MODE = sys.argv[3] if len(sys.argv) > 3 else "bench"
LENGTHS = (128, 512)
BATCHES = (1, 2, 4, 8, 16)
GEN = 64
CHECK = 8
WARM = 2
ROUNDS = 5
WORKERS = 4


def layer_module(layer, config, batch):
    return BatchedDecodeLayer(
        layer,
        config.num_attention_heads,
        config.num_key_value_heads,
        config.head_dim,
        config.rms_norm_eps,
        batch,
    ).eval()


def token_step(model, token_ids, position):
    ids = torch.tensor(token_ids, dtype=torch.long).view(len(token_ids), 1)
    hidden = model.model.embed_tokens(ids)
    position_ids = torch.full((len(token_ids), 1), position, dtype=torch.long)
    cos, sin = model.model.rotary_emb(hidden, position_ids)
    return (hidden[:, 0].detach().contiguous(),
            cos[:, 0].detach().contiguous(),
            sin[:, 0].detach().contiguous())


def capture_decode_inputs(model, caches, token_ids, position, capacity, batch):
    state, cos, sin = token_step(model, token_ids, position)
    mask = decode_mask(capacity, position + 1, torch.float16)
    slot = decode_slot(capacity, position, torch.float16)
    saved = []
    with torch.inference_mode():
        for index, layer in enumerate(model.model.layers):
            module = layer_module(layer, model.config, batch)
            key_cache = replicate_cache(caches[index][0], batch, capacity)
            value_cache = replicate_cache(caches[index][1], batch, capacity)
            saved.append((state.detach().contiguous(), key_cache, value_cache))
            state, _, _ = module(state, cos, sin, key_cache, value_cache, mask, slot)
            state = state.detach().contiguous()
    return saved, cos, sin, mask, slot, state


def compile_decode(model, device, price, saved, cos, sin, mask, slot, final_state, batch, length):
    programs = []
    start = time.perf_counter()
    for index, layer in enumerate(model.model.layers):
        module = layer_module(layer, model.config, batch)
        state, key_cache, value_cache = saved[index]
        program = compile_graph(
            trace_graph(module),
            (state, cos, sin, key_cache, value_cache, mask, slot),
            device, price, calls=10000, rel_tol=2e-2,
        )
        programs.append(program)
        drop_parameters(layer)
        if index % 6 == 5:
            gc.collect()
            print("compiled decode layer", index, "batch", batch, "length", length, flush=True)
    head = Head(model.model.norm, model.lm_head, model.config.rms_norm_eps).eval()
    head_program = compile_graph(
        trace_graph(head), (final_state.detach().contiguous(),),
        device, price, calls=10000, rel_tol=2e-2,
    )
    drop_parameters(model.model.norm)
    drop_parameters(model.lm_head)
    gc.collect()
    return programs, head_program, time.perf_counter() - start


def folda_decode(model, packed, steps):
    batch = packed["batch"]
    capacity = packed["capacity"]
    caches = [
        (replicate_cache(key, batch, capacity), replicate_cache(value, batch, capacity))
        for key, value in packed["caches"]
    ]
    token_ids = [packed["first"]] * batch
    length = packed["length"]
    rows = [[token] for token in token_ids]
    for step in range(steps):
        position = length + step
        state, cos, sin = token_step(model, token_ids, position)
        mask = decode_mask(capacity, position + 1, torch.float16)
        slot = decode_slot(capacity, position, torch.float16)
        for index, program in enumerate(packed["programs"]):
            key_cache, value_cache = caches[index]
            state, key_cache, value_cache = program(
                state.detach().contiguous(),
                cos.detach().contiguous(),
                sin.detach().contiguous(),
                key_cache.detach().contiguous(),
                value_cache.detach().contiguous(),
                mask.detach().contiguous(),
                slot.detach().contiguous(),
            )
            state = state.detach().contiguous()
            caches[index] = (
                key_cache.detach().contiguous(),
                value_cache.detach().contiguous(),
            )
        logits = packed["head"](state)
        token_ids = [int(logits[row].argmax()) for row in range(batch)]
        for row, token in enumerate(token_ids):
            rows[row].append(token)
    return rows


def median_time(fn):
    for _ in range(WARM):
        fn()
    samples = []
    for _ in range(ROUNDS):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    return samples


def prepare_length(length, device, price):
    model = load_model()
    ids = ids_for(length)
    reference, _ = hf_generate(model, ids, CHECK)
    print(json.dumps({"length": length, "hf_tokens": reference}), flush=True)
    packed_prefill = compile_prefill(model, device, price, length)
    caches, prefill_logits = run_prefill(model, packed_prefill)
    first = int(prefill_logits[-1].argmax())
    prefill_compile_s = packed_prefill["compile_s"]
    del packed_prefill, model
    gc.collect()
    if first != reference[0]:
        raise SystemExit(f"prefill token mismatch at length {length}")
    return caches, first, reference, prefill_compile_s


def prepare_batch(length, batch, caches, first, reference, device, price):
    model = load_model()
    capacity = length + GEN
    token_ids = [first] * batch
    saved, cos, sin, mask, slot, final_state = capture_decode_inputs(
        model, caches, token_ids, length, capacity, batch
    )
    programs, head, decode_compile_s = compile_decode(
        model, device, price, saved, cos, sin, mask, slot, final_state, batch, length
    )
    packed = {
        "length": length,
        "batch": batch,
        "capacity": capacity,
        "programs": programs,
        "head": head,
        "caches": caches,
        "first": first,
        "model": model,
    }
    got = folda_decode(model, packed, CHECK - 1)
    match = all(row == reference for row in got)
    print(json.dumps({
        "length": length,
        "batch": batch,
        "folda_tokens": got[0],
        "match": match,
        "decode_compile_s": decode_compile_s,
    }), flush=True)
    if not match:
        raise SystemExit(f"decode tokens diverged at length {length} batch {batch}")
    packed["decode_compile_s"] = decode_compile_s
    return packed


def smoke(device, price):
    model = load_model()
    batch = 2
    length = 32
    layer = model.model.layers[0]
    module = layer_module(layer, model.config, batch)
    hidden = torch.randn(batch, model.config.hidden_size, dtype=torch.float16)
    cos = torch.randn(batch, model.config.head_dim, dtype=torch.float16)
    sin = torch.randn(batch, model.config.head_dim, dtype=torch.float16)
    capacity = length + 4
    key = torch.randn(batch, capacity, model.config.num_key_value_heads * model.config.head_dim, dtype=torch.float16)
    value = torch.randn_like(key)
    mask = decode_mask(capacity, length + 1, torch.float16)
    slot = decode_slot(capacity, length, torch.float16)
    with torch.inference_mode():
        reference = module(hidden, cos, sin, key, value, mask, slot)
    program = compile_graph(
        trace_graph(module), (hidden, cos, sin, key, value, mask, slot),
        device, price, calls=10000, rel_tol=2e-2,
    )
    with torch.inference_mode():
        got = program(hidden, cos, sin, key, value, mask, slot)
    print("batch_decode",
          (got[0].float() - reference[0].float()).abs().max().item(),
          bool(torch.isfinite(got[0]).all()),
          flush=True)


def main():
    torch.set_num_threads(4)
    device = Device(LIB, workers=WORKERS)
    price = gemm_model(tile=device.tile, workers=device.workers, composed=True)
    if MODE == "smoke":
        smoke(device, price)
        return
    rows = []
    for length in LENGTHS:
        caches, first, reference, prefill_compile_s = prepare_length(length, device, price)
        for batch in BATCHES:
            packed = prepare_batch(length, batch, caches, first, reference, device, price)
            model = packed["model"]
            samples = median_time(
                lambda packed=packed, model=model: folda_decode(model, packed, GEN)
            )
            median_s = statistics.median(samples)
            row = {
                "method": "folda-compiled",
                "length": length,
                "batch": batch,
                "gen": GEN,
                "decode_ms": median_s * 1000.0,
                "decode_tok_s": batch * GEN / median_s,
                "decode_seq_tok_s": GEN / median_s,
                "decode_samples_s": samples,
                "prefill_compile_s": prefill_compile_s,
                "decode_compile_s": packed["decode_compile_s"],
                "match": True,
            }
            rows.append(row)
            print(json.dumps({k: row[k] for k in row if k != "decode_samples_s"}), flush=True)
            del packed, model
            gc.collect()
        del caches
        gc.collect()
    OUT.write_text(json.dumps({
        "method": "folda-compiled",
        "dtype": "float16",
        "workers": WORKERS,
        "threads": torch.get_num_threads(),
        "warm": WARM,
        "rounds": ROUNDS,
        "timer": "decode excludes prefill and compile",
        "throughput": "aggregate tokens across the batch",
        "rows": rows,
    }, indent=2) + "\n")
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
