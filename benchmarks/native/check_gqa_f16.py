#!/usr/bin/env python3
"""Check and time the generated FP16 grouped-attention operator."""
from __future__ import annotations

import ctypes as ct
import json
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "compiler"))
from folda.grouped import GroupedAttention

LIB = Path(sys.argv[1])
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else None
HEADS, KV_HEADS, DIM = 32, 8, 128
WORKERS = 4
LENGTHS = (32, 128, 512)


def causal_mask(tokens):
    mask = torch.zeros(tokens, tokens, dtype=torch.float16)
    return mask.masked_fill(torch.triu(torch.ones(tokens, tokens, dtype=torch.bool), 1),
                            torch.finfo(torch.float16).min)


def native_call(lib, query, key, value, mask, scale):
    out = torch.empty_like(query)
    status = lib.folda_gqa_f16(
        query.shape[0], key.shape[0], HEADS, KV_HEADS, DIM,
        query.data_ptr(), key.data_ptr(), value.data_ptr(), mask.data_ptr(),
        out.data_ptr(), scale, WORKERS)
    if status:
        raise RuntimeError("native grouped attention failed", status)
    return out


def median_ms(fn, warm=2, rounds=7):
    for _ in range(warm):
        fn()
    samples = []
    for _ in range(rounds):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(samples), samples


def main():
    torch.set_num_threads(4)
    lib = ct.CDLL(str(LIB.resolve()))
    lib.folda_gqa_f16.argtypes = [ct.c_int] * 5 + [ct.c_void_p] * 5 + [ct.c_float, ct.c_int]
    lib.folda_gqa_f16.restype = ct.c_int
    module = GroupedAttention(HEADS, KV_HEADS, DIM).eval().half()
    rows = []
    for tokens in LENGTHS:
        generator = torch.Generator().manual_seed(7619 + tokens)
        query = torch.randn(tokens, HEADS * DIM, generator=generator, dtype=torch.float16)
        key = torch.randn(tokens, KV_HEADS * DIM, generator=generator, dtype=torch.float16)
        value = torch.randn(tokens, KV_HEADS * DIM, generator=generator, dtype=torch.float16)
        mask = causal_mask(tokens)
        reference = module(query, key, value, mask)
        got = native_call(lib, query, key, value, mask, module.scale)
        delta = (got.float() - reference.float()).abs().max().item()
        finite = bool(torch.isfinite(got).all())
        native_ms, native_samples = median_ms(
            lambda: native_call(lib, query, key, value, mask, module.scale))
        torch_ms, torch_samples = median_ms(lambda: module(query, key, value, mask))
        row = {
            "tokens": tokens,
            "max_abs": delta,
            "finite": finite,
            "native_ms": native_ms,
            "torch_ms": torch_ms,
            "native_samples_ms": native_samples,
            "torch_samples_ms": torch_samples,
        }
        rows.append(row)
        print(json.dumps({k: row[k] for k in row if not k.endswith("samples_ms")}), flush=True)
        if not finite or delta > 5e-2:
            raise SystemExit("grouped attention check failed")
    payload = {"workers": WORKERS, "threads": torch.get_num_threads(), "rows": rows}
    if OUT:
        OUT.write_text(json.dumps(payload, indent=2) + "\n")
        print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
