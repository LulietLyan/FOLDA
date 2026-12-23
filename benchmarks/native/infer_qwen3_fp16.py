#!/usr/bin/env python3
"""Qwen3-8B FP16 inference with FOLDA Linear on Apple M4 CPU."""
from __future__ import annotations

import ctypes as ct
import gc
import json
import os
import statistics
import sys
import time
from pathlib import Path

import torch
from torch import nn
from transformers import AutoModelForCausalLM

MODEL = Path("/Users/ai_group/LiangJM_Workspace/models/Qwen3-8B-fp16")
LIB = Path(sys.argv[1])
OUT = Path(sys.argv[2])
MODE = sys.argv[3] if len(sys.argv) > 3 else "bench"
LENGTHS = (128, 512)
GEN = 64
WARM = 2
ROUNDS = 5
SEED = 7619
WORKERS = 4
CAPACITY = 512


class Library:
    def __init__(self, path: Path):
        lib = ct.CDLL(str(path.resolve()))
        p, i = ct.c_void_p, ct.c_int
        lib.folda_bank_f16.argtypes = [i, i, i, p]
        lib.folda_bank_f16.restype = p
        lib.folda_free_f16.argtypes = [p]
        lib.folda_free_f16.restype = None
        lib.folda_f16_workspace_bytes.argtypes = [i, i, i, i]
        lib.folda_f16_workspace_bytes.restype = ct.c_longlong
        lib.folda_linear_f16.argtypes = [p, i, p, p, ct.c_longlong, p, p, i]
        lib.folda_linear_f16.restype = i
        lib.folda_f16_sme.restype = i
        self.lib = lib


class Workspace:
    def __init__(self):
        self.buf = torch.empty(0, dtype=torch.uint8)

    def ensure(self, nbytes: int) -> torch.Tensor:
        if self.buf.numel() < nbytes:
            self.buf = torch.empty(nbytes, dtype=torch.uint8)
        return self.buf


WORK = Workspace()


class FoldaLinear(nn.Module):
    def __init__(self, linear: nn.Linear, library: Library, workers: int, capacity: int):
        super().__init__()
        if linear.weight.dtype != torch.float16 or linear.weight.device.type != "cpu":
            raise ValueError("FOLDA Linear expects a CPU FP16 weight")
        weight = linear.weight.detach().contiguous()
        self.in_features = int(linear.in_features)
        self.out_features = int(linear.out_features)
        self.workers = workers
        self.capacity = capacity
        self.lib = library.lib
        self.ptr = self.lib.folda_bank_f16(
            capacity, self.out_features, self.in_features, weight.data_ptr()
        )
        if not self.ptr:
            raise RuntimeError("FP16 bank allocation failed")
        if linear.bias is None:
            self.bias_f32 = None
        else:
            self.bias_f32 = linear.bias.detach().float().contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype != torch.float16 or x.device.type != "cpu":
            raise ValueError("FOLDA Linear expects a CPU FP16 activation")
        lead = x.shape[:-1]
        flat = x.reshape(-1, self.in_features).contiguous()
        rows = int(flat.shape[0])
        if rows < 1 or rows > self.capacity:
            raise ValueError(f"row count {rows} exceeds packed capacity {self.capacity}")
        need = int(self.lib.folda_f16_workspace_bytes(
            rows, self.out_features, self.in_features, self.workers
        ))
        workspace = WORK.ensure(need)
        out = torch.empty((rows, self.out_features), dtype=torch.float16)
        bias = None if self.bias_f32 is None else self.bias_f32.data_ptr()
        status = self.lib.folda_linear_f16(
            self.ptr, rows, flat.data_ptr(), workspace.data_ptr(),
            workspace.numel(), out.data_ptr(), bias, self.workers,
        )
        if status:
            raise RuntimeError(f"folda_linear_f16 failed with status {status}")
        return out.reshape(*lead, self.out_features)

    def release(self) -> None:
        if self.ptr:
            self.lib.folda_free_f16(self.ptr)
            self.ptr = None


def replace_linears(model: nn.Module, library: Library) -> int:
    replaced = 0
    for module in model.modules():
        for name, child in list(module.named_children()):
            if isinstance(child, nn.Linear):
                setattr(module, name, FoldaLinear(child, library, WORKERS, CAPACITY))
                replaced += 1
                if replaced % 16 == 0:
                    gc.collect()
    return replaced


def rss_gb() -> float:
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 ** 3)


@torch.inference_mode()
def prefill(model, ids):
    return model(input_ids=ids, use_cache=True)


@torch.inference_mode()
def decode(model, ids, steps: int):
    out = model(input_ids=ids, use_cache=True)
    past = out.past_key_values
    token = out.logits[:, -1:].argmax(dim=-1)
    for _ in range(steps):
        out = model(input_ids=token, past_key_values=past, use_cache=True)
        past = out.past_key_values
        token = out.logits[:, -1:].argmax(dim=-1)
    return token


def timed(fn, warm: int, rounds: int) -> list[float]:
    for _ in range(warm):
        fn()
    samples = []
    for _ in range(rounds):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    return samples


def load_model():
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float16, local_files_only=True, low_cpu_mem_usage=True
    )
    model.to("cpu")
    model.eval()
    return model


def ids_for(length: int) -> torch.Tensor:
    return torch.randint(
        100, 1000, (1, length), dtype=torch.long,
        generator=torch.Generator().manual_seed(SEED + length),
    )


def check(library: Library) -> dict:
    model = load_model()
    ids = ids_for(32)
    eager = prefill(model, ids).logits[0, -1].float().clone()
    eager_token = int(eager.argmax())
    del model
    gc.collect()
    model = load_model()
    replaced = replace_linears(model, library)
    gc.collect()
    got = prefill(model, ids).logits[0, -1].float()
    delta = (got - eager).abs()
    token = int(got.argmax())
    generated = []
    out = prefill(model, ids)
    past = out.past_key_values
    tok = out.logits[:, -1:].argmax(dim=-1)
    generated.append(int(tok))
    for _ in range(4):
        out = model(input_ids=tok, past_key_values=past, use_cache=True)
        past = out.past_key_values
        tok = out.logits[:, -1:].argmax(dim=-1)
        generated.append(int(tok))
    report = {
        "replaced": replaced,
        "sme": int(library.lib.folda_f16_sme()),
        "eager_argmax": eager_token,
        "folda_argmax": token,
        "max_abs": float(delta.max()),
        "mean_abs": float(delta.mean()),
        "finite": bool(torch.isfinite(got).all()),
        "generated": generated,
        "rss_gb": rss_gb(),
    }
    print(json.dumps(report), flush=True)
    if replaced != 253 or not report["finite"]:
        raise SystemExit("FP16 replacement check failed")
    return report


def bench(library: Library) -> dict:
    load_start = time.perf_counter()
    model = load_model()
    load_s = time.perf_counter() - load_start
    pack_start = time.perf_counter()
    replaced = replace_linears(model, library)
    gc.collect()
    pack_s = time.perf_counter() - pack_start
    print(json.dumps({
        "replaced": replaced, "load_s": load_s, "pack_s": pack_s,
        "rss_gb": rss_gb(), "sme": int(library.lib.folda_f16_sme()),
    }), flush=True)
    if replaced != 253:
        raise SystemExit(f"expected 253 Linear modules, replaced {replaced}")

    rows = []
    checks = {}
    for length in LENGTHS:
        ids = ids_for(length)
        logits = prefill(model, ids).logits
        finite = bool(torch.isfinite(logits).all())
        checks[str(length)] = {
            "finite": finite,
            "argmax": int(logits[0, -1].argmax()),
            "logit_dtype": str(logits.dtype),
            "ids_seed": SEED + length,
        }
        if not finite:
            raise SystemExit(f"non-finite logits at length {length}")
        prefill_s = timed(lambda: prefill(model, ids), WARM, ROUNDS)
        decode_s = timed(lambda: decode(model, ids, GEN), WARM, ROUNDS)
        row = {
            "method": "folda-fp16",
            "cache": "dynamic",
            "length": length,
            "gen": GEN,
            "prefill_ms": statistics.median(prefill_s) * 1000.0,
            "prefill_tok_s": length / statistics.median(prefill_s),
            "decode_ms": statistics.median(decode_s) * 1000.0,
            "decode_tok_s": GEN / statistics.median(decode_s),
            "prefill_samples_s": prefill_s,
            "decode_samples_s": decode_s,
        }
        rows.append(row)
        print(json.dumps({k: row[k] for k in row if not k.endswith("_samples_s")}), flush=True)

    return {
        "method": "folda-fp16",
        "model": str(MODEL),
        "dtype": "float16",
        "device": "cpu",
        "torch": torch.__version__,
        "threads": torch.get_num_threads(),
        "workers": WORKERS,
        "capacity": CAPACITY,
        "load_s": load_s,
        "pack_s": pack_s,
        "replaced": replaced,
        "warm": WARM,
        "rounds": ROUNDS,
        "rss_gb": rss_gb(),
        "check": checks,
        "rows": rows,
        "veclib": os.environ.get("VECLIB_MAXIMUM_THREADS"),
    }


def main() -> None:
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    library = Library(LIB)
    print(
        "torch", torch.__version__,
        "threads", torch.get_num_threads(),
        "sme", int(library.lib.folda_f16_sme()),
        "mode", MODE,
        flush=True,
    )
    if MODE == "check":
        payload = check(library)
    elif MODE == "bench":
        payload = bench(library)
    else:
        raise SystemExit("mode must be check or bench")
    OUT.write_text(json.dumps(payload, indent=2) + "\n")
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
