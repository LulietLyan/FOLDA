#!/usr/bin/env python3
"""Qwen3-8B FP16 decode using FOLDA-compiled decoder operators."""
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
from infer_qwen3_folda_prefill import Head, drop_parameters, embed_inputs, ids_for
from qwen3_layers import causal_mask
from qwen3_folda_decode_layers import (
    DecodeLayer,
    PrefillCacheLayer,
    decode_mask,
    decode_slot,
    pad_cache,
)

MODEL = Path("/Users/ai_group/LiangJM_Workspace/models/Qwen3-8B-fp16")
LIB = Path(sys.argv[1])
OUT = Path(sys.argv[2])
MODE = sys.argv[3] if len(sys.argv) > 3 else "bench"
LENGTHS = (128, 512)
GEN = 64
CHECK = 8
WARM = 2
ROUNDS = 5
WORKERS = 4


def load_model():
    return AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float16, local_files_only=True, low_cpu_mem_usage=True
    ).eval()


def layer_module(layer, config, kind):
    cls = PrefillCacheLayer if kind == "prefill" else DecodeLayer
    return cls(
        layer,
        config.num_attention_heads,
        config.num_key_value_heads,
        config.head_dim,
        config.rms_norm_eps,
    ).eval()


@torch.inference_mode()
def hf_generate(model, ids, steps):
    out = model(input_ids=ids, use_cache=True)
    past = out.past_key_values
    token = out.logits[:, -1:].argmax(dim=-1)
    tokens = [int(token)]
    logits = [out.logits[0, -1].float().clone()]
    for _ in range(steps - 1):
        out = model(input_ids=token, past_key_values=past, use_cache=True)
        past = out.past_key_values
        token = out.logits[:, -1:].argmax(dim=-1)
        tokens.append(int(token))
        logits.append(out.logits[0, -1].float().clone())
    return tokens, logits


def token_step(model, token_id, position):
    ids = torch.tensor([[token_id]], dtype=torch.long)
    hidden = model.model.embed_tokens(ids)
    position_ids = torch.tensor([[position]], dtype=torch.long)
    cos, sin = model.model.rotary_emb(hidden, position_ids)
    return (hidden[0].detach().contiguous(),
            cos[0].detach().contiguous(),
            sin[0].detach().contiguous())


def compile_prefill(model, device, price, length):
    ids = ids_for(length)
    hidden, cos, sin = embed_inputs(model, ids)
    mask = causal_mask(length, torch.float16)
    programs = []
    caches = []
    start = time.perf_counter()
    state = hidden
    with torch.inference_mode():
        for index, layer in enumerate(model.model.layers):
            module = layer_module(layer, model.config, "prefill")
            captured = state.detach().contiguous()
            program = compile_graph(
                trace_graph(module), (captured, cos, sin, mask), device, price,
                calls=10000, rel_tol=2e-2,
            )
            state, key, value = program(captured, cos, sin, mask)
            state = state.detach().contiguous()
            caches.append((key.detach().contiguous(), value.detach().contiguous()))
            programs.append(program)
            drop_parameters(layer)
            if index % 6 == 5:
                gc.collect()
                print("compiled prefill layer", index, "length", length, flush=True)
        head = Head(model.model.norm, model.lm_head, model.config.rms_norm_eps).eval()
        head_program = compile_graph(
            trace_graph(head), (state,), device, price, calls=10000, rel_tol=2e-2,
        )
        logits = head_program(state)
    drop_parameters(model.model.norm)
    drop_parameters(model.lm_head)
    gc.collect()
    return {
        "ids": ids,
        "programs": programs,
        "head": head_program,
        "cos": cos,
        "sin": sin,
        "mask": mask,
        "caches": caches,
        "logits": logits.detach().contiguous(),
        "compile_s": time.perf_counter() - start,
    }


def run_prefill(model, packed):
    state, _, _ = embed_inputs(model, packed["ids"])
    caches = []
    for program in packed["programs"]:
        state, key, value = program(
            state.detach().contiguous(), packed["cos"], packed["sin"], packed["mask"]
        )
        state = state.detach().contiguous()
        caches.append((key.detach().contiguous(), value.detach().contiguous()))
    logits = packed["head"](state.detach().contiguous())
    return caches, logits


def capture_decode_inputs(model, caches, token_id, position, capacity):
    state, cos, sin = token_step(model, token_id, position)
    mask = decode_mask(capacity, position + 1, torch.float16)
    slot = decode_slot(capacity, position, torch.float16)
    saved = []
    with torch.inference_mode():
        for index, layer in enumerate(model.model.layers):
            module = layer_module(layer, model.config, "decode")
            key_cache = pad_cache(caches[index][0], capacity)
            value_cache = pad_cache(caches[index][1], capacity)
            saved.append((
                state.detach().contiguous(),
                key_cache,
                value_cache,
            ))
            state, key_cache, value_cache = module(
                state, cos, sin, key_cache, value_cache, mask, slot
            )
            state = state.detach().contiguous()
            caches[index] = (key_cache.detach().contiguous(), value_cache.detach().contiguous())
    return saved, cos, sin, mask, slot, state


def compile_decode(model, device, price, saved, cos, sin, mask, slot, final_state, length):
    programs = []
    start = time.perf_counter()
    for index, layer in enumerate(model.model.layers):
        module = layer_module(layer, model.config, "decode")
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
            print("compiled decode layer", index, "length", length, flush=True)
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
    capacity = packed["capacity"]
    caches = [
        (pad_cache(key, capacity), pad_cache(value, capacity))
        for key, value in packed["caches"]
    ]
    token = int(packed["prefill_logits"][-1].argmax())
    tokens = [token]
    length = packed["length"]
    for step in range(steps):
        position = length + step
        state, cos, sin = token_step(model, token, position)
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
        token = int(logits[-1].argmax())
        tokens.append(token)
    return tokens


def median_time(fn):
    for _ in range(WARM):
        fn()
    samples = []
    for _ in range(ROUNDS):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    return samples


def prepare(length, device, price):
    model = load_model()
    ids = ids_for(length)
    reference, ref_logits = hf_generate(model, ids, CHECK)
    print(json.dumps({"length": length, "hf_tokens": reference}), flush=True)
    packed_prefill = compile_prefill(model, device, price, length)
    caches, prefill_logits = run_prefill(model, packed_prefill)
    first = int(prefill_logits[-1].argmax())
    prefill_compile_s = packed_prefill["compile_s"]
    del packed_prefill, model
    gc.collect()

    model = load_model()
    capacity = length + GEN
    saved, cos, sin, mask, slot, final_state = capture_decode_inputs(
        model, [(k.clone(), v.clone()) for k, v in caches], first, length, capacity
    )
    programs, head, decode_compile_s = compile_decode(
        model, device, price, saved, cos, sin, mask, slot, final_state, length
    )
    packed = {
        "length": length,
        "capacity": capacity,
        "programs": programs,
        "head": head,
        "caches": caches,
        "prefill_logits": prefill_logits.detach().contiguous(),
        "model": model,
    }
    got = folda_decode(model, packed, CHECK - 1)
    match = got == reference
    print(json.dumps({
        "length": length,
        "folda_tokens": got,
        "match": match,
        "prefill_argmax": first,
        "hf_argmax": reference[0],
        "prefill_compile_s": prefill_compile_s,
        "decode_compile_s": decode_compile_s,
    }), flush=True)
    if not match:
        raise SystemExit(f"decode tokens diverged at length {length}")
    packed["reference"] = reference
    packed["ref_logits"] = ref_logits
    packed["prefill_compile_s"] = prefill_compile_s
    packed["decode_compile_s"] = decode_compile_s
    return packed


def smoke(device, price):
    length = 32
    model = load_model()
    layer = model.model.layers[0]
    ids = ids_for(length)
    hidden, cos, sin = embed_inputs(model, ids)
    mask = causal_mask(length, torch.float16)
    module = layer_module(layer, model.config, "prefill")
    with torch.inference_mode():
        rewritten = module(hidden, cos, sin, mask)
    program = compile_graph(
        trace_graph(module), (hidden, cos, sin, mask), device, price,
        calls=10000, rel_tol=2e-2,
    )
    with torch.inference_mode():
        got = program(hidden, cos, sin, mask)
    print("prefill_cache",
          (got[0].float() - rewritten[0].float()).abs().max().item(),
          (got[1].float() - rewritten[1].float()).abs().max().item(),
          flush=True)
    capacity = length + 4
    key = pad_cache(got[1], capacity)
    value = pad_cache(got[2], capacity)
    token = 42
    state, cos1, sin1 = token_step(model, token, length)
    dmask = decode_mask(capacity, length + 1, torch.float16)
    slot = decode_slot(capacity, length, torch.float16)
    decode = layer_module(layer, model.config, "decode")
    with torch.inference_mode():
        reference = decode(state, cos1, sin1, key, value, dmask, slot)
    decode_program = compile_graph(
        trace_graph(decode), (state, cos1, sin1, key, value, dmask, slot),
        device, price, calls=10000, rel_tol=2e-2,
    )
    with torch.inference_mode():
        decoded = decode_program(state, cos1, sin1, key, value, dmask, slot)
    print("decode_layer",
          (decoded[0].float() - reference[0].float()).abs().max().item(),
          (decoded[1].float() - reference[1].float()).abs().max().item(),
          bool(torch.isfinite(decoded[0]).all()),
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
        packed = prepare(length, device, price)
        model = packed["model"]
        samples = median_time(lambda packed=packed, model=model: folda_decode(model, packed, GEN))
        row = {
            "method": "folda-compiled",
            "length": length,
            "gen": GEN,
            "decode_ms": statistics.median(samples) * 1000.0,
            "decode_tok_s": GEN / statistics.median(samples),
            "decode_samples_s": samples,
            "prefill_compile_s": packed["prefill_compile_s"],
            "decode_compile_s": packed["decode_compile_s"],
            "match": True,
            "tokens": packed["reference"],
        }
        rows.append(row)
        print(json.dumps({k: row[k] for k in row if k != "decode_samples_s"}), flush=True)
        del packed, model
        gc.collect()
    OUT.write_text(json.dumps({
        "method": "folda-compiled",
        "dtype": "float16",
        "workers": WORKERS,
        "threads": torch.get_num_threads(),
        "warm": WARM,
        "rounds": ROUNDS,
        "timer": "decode excludes prefill and compile",
        "rows": rows,
    }, indent=2) + "\n")
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
