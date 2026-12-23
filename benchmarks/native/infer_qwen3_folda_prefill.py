#!/usr/bin/env python3
"""Qwen3-8B FP16 prefill using FOLDA-compiled decoder operators."""
from __future__ import annotations

import gc
import json
import statistics
import sys
import time
from pathlib import Path

import torch
from torch import fx, nn
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "compiler"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from folda.arena import Device
from folda.graph_plan import compile_graph
from folda.price import gemm_model
from folda.grouped import trace_graph
from probe_qwen3_folda_ops import Layer, RMSNorm, causal_mask

MODEL = Path("/Users/ai_group/LiangJM_Workspace/models/Qwen3-8B-fp16")
LIB = Path(sys.argv[1])
OUT = Path(sys.argv[2])
LENGTHS = (128, 512)
WARM = 2
ROUNDS = 5
SEED = 7619
WORKERS = 4


class Head(nn.Module):
    def __init__(self, norm, lm_head, eps):
        super().__init__()
        self.norm = RMSNorm(norm.weight, eps)
        self.lm_head = lm_head

    def forward(self, x):
        return self.lm_head(self.norm(x))


def drop_parameters(module):
    for param in module.parameters():
        param.data = torch.empty(0, dtype=param.dtype)


def ids_for(length):
    return torch.randint(
        100, 1000, (1, length), dtype=torch.long,
        generator=torch.Generator().manual_seed(SEED + length),
    )


def embed_inputs(model, ids):
    hidden = model.model.embed_tokens(ids)
    position = torch.arange(ids.shape[1]).unsqueeze(0)
    cos, sin = model.model.rotary_emb(hidden, position)
    return (hidden[0].detach().contiguous(),
            cos[0].detach().contiguous(),
            sin[0].detach().contiguous())


@torch.inference_mode()
def hf_prefill(model, ids):
    return model(input_ids=ids, use_cache=False).logits


def capture_layer_inputs(model, ids):
    saved = []

    def hook(_module, args):
        saved.append(args[0][0].detach().contiguous())

    handles = [layer.register_forward_pre_hook(hook) for layer in model.model.layers]
    logits = hf_prefill(model, ids)
    for handle in handles:
        handle.remove()
    hidden, cos, sin = embed_inputs(model, ids)
    return saved, hidden, cos, sin, logits


def compile_length(model, device, price, length):
    ids = ids_for(length)
    saved, hidden, cos, sin, logits = capture_layer_inputs(model, ids)
    mask = causal_mask(length, torch.float16)
    programs = []
    start = time.perf_counter()
    for index, layer in enumerate(model.model.layers):
        module = Layer(
            layer,
            model.config.num_attention_heads,
            model.config.num_key_value_heads,
            model.config.head_dim,
            model.config.rms_norm_eps,
        ).eval()
        gm = trace_graph(module)
        program = compile_graph(
            gm, (saved[index], cos, sin, mask), device, price, calls=10000,
            rel_tol=2e-2,
        )
        programs.append(program)
        drop_parameters(layer)
        if index % 6 == 5:
            gc.collect()
            print("compiled layer", index, "length", length, flush=True)
    head = Head(model.model.norm, model.lm_head, model.config.rms_norm_eps).eval()
    # Final hidden is the last layer output. Recompute it with compiled layers.
    state = hidden
    for program in programs:
        state = program(state.detach().contiguous(), cos, sin, mask).detach().contiguous()
    head_program = compile_graph(
        trace_graph(head), (state,), device, price, calls=10000,
        rel_tol=2e-2,
    )
    drop_parameters(model.model.norm)
    drop_parameters(model.lm_head)
    gc.collect()
    compile_s = time.perf_counter() - start
    return {
        "ids": ids,
        "programs": programs,
        "head": head_program,
        "cos": cos,
        "sin": sin,
        "mask": mask,
        "hf_argmax": int(logits[0, -1].argmax()),
        "compile_s": compile_s,
    }


@torch.inference_mode()
def folda_prefill(model, packed):
    state, _, _ = embed_inputs(model, packed["ids"])
    for program in packed["programs"]:
        state = program(state.detach().contiguous(), packed["cos"], packed["sin"], packed["mask"]).detach().contiguous()
    return packed["head"](state)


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
    torch.set_num_threads(4)
    device = Device(LIB, workers=WORKERS)
    price = gemm_model(tile=device.tile, workers=device.workers, composed=True)
    rows = []
    for length in LENGTHS:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL, dtype=torch.float16, local_files_only=True, low_cpu_mem_usage=True
        ).eval()
        packed = compile_length(model, device, price, length)
        logits = folda_prefill(model, packed)
        argmax = int(logits[-1].argmax())
        finite = bool(torch.isfinite(logits).all())
        print(json.dumps({
            "length": length,
            "compile_s": packed["compile_s"],
            "hf_argmax": packed["hf_argmax"],
            "folda_argmax": argmax,
            "finite": finite,
        }), flush=True)
        if not finite:
            raise SystemExit("non-finite FOLDA logits")
        samples = median_time(lambda packed=packed, model=model: folda_prefill(model, packed))
        row = {
            "method": "folda-compiled",
            "length": length,
            "prefill_ms": statistics.median(samples) * 1000.0,
            "prefill_tok_s": length / statistics.median(samples),
            "prefill_samples_s": samples,
            "compile_s": packed["compile_s"],
            "hf_argmax": packed["hf_argmax"],
            "folda_argmax": argmax,
            "match": argmax == packed["hf_argmax"],
        }
        rows.append(row)
        print(json.dumps({k: row[k] for k in row if k != "prefill_samples_s"}), flush=True)
        del model, packed
        gc.collect()
    OUT.write_text(json.dumps({
        "method": "folda-compiled",
        "dtype": "float16",
        "workers": WORKERS,
        "threads": torch.get_num_threads(),
        "warm": WARM,
        "rounds": ROUNDS,
        "rows": rows,
    }, indent=2) + "\n")
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
