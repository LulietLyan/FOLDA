#!/usr/bin/env python3
"""Compare FOLDA FP16 widening FMOPA with the same library's NEON fallback."""
from __future__ import annotations

import ctypes as ct
import json
import statistics
import sys
import time
from pathlib import Path

import torch

SME_LIB = Path(sys.argv[1])
NEON_LIB = Path(sys.argv[2])
OUT = Path(sys.argv[3])
WORKERS = 4
SHAPES = (
    ("q_proj", 4096, 4096),
    ("kv_proj", 1024, 4096),
    ("gate_proj", 12288, 4096),
    ("down_proj", 4096, 12288),
)
LENGTHS = (128, 512)


def load(path):
    lib = ct.CDLL(str(path.resolve()))
    lib.folda_bank_f16.argtypes = [ct.c_int, ct.c_int, ct.c_int, ct.c_void_p]
    lib.folda_bank_f16.restype = ct.c_void_p
    lib.folda_free_f16.argtypes = [ct.c_void_p]
    lib.folda_f16_workspace_bytes.argtypes = [ct.c_int] * 4
    lib.folda_f16_workspace_bytes.restype = ct.c_longlong
    lib.folda_linear_f16.argtypes = [
        ct.c_void_p, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_longlong,
        ct.c_void_p, ct.c_void_p, ct.c_int,
    ]
    lib.folda_linear_f16.restype = ct.c_int
    lib.folda_f16_sme.restype = ct.c_int
    return lib


def measure(lib, rows, cols, depth):
    generator = torch.Generator().manual_seed(19 + rows + cols + depth)
    weight = torch.randn(cols, depth, generator=generator, dtype=torch.float16).contiguous()
    inputs = torch.randn(rows, depth, generator=generator, dtype=torch.float16).contiguous()
    plan = lib.folda_bank_f16(rows, cols, depth, weight.data_ptr())
    if not plan:
        raise RuntimeError("bank allocation failed")
    need = lib.folda_f16_workspace_bytes(rows, cols, depth, WORKERS)
    workspace = torch.empty(need, dtype=torch.uint8)
    output = torch.empty(rows, cols, dtype=torch.float16)

    def once():
        status = lib.folda_linear_f16(
            plan, rows, inputs.data_ptr(), workspace.data_ptr(), need,
            output.data_ptr(), None, WORKERS)
        if status:
            raise RuntimeError("linear failed", status)

    for _ in range(3):
        once()
    samples = []
    for _ in range(7):
        start = time.perf_counter()
        once()
        samples.append((time.perf_counter() - start) * 1000.0)
    result = output.clone()
    lib.folda_free_f16(plan)
    return statistics.median(samples), result


def main():
    torch.set_num_threads(4)
    sme = load(SME_LIB)
    neon = load(NEON_LIB)
    if sme.folda_f16_sme() != 1 or neon.folda_f16_sme() != 0:
        raise SystemExit("library SME flags do not match the trial")
    rows = []
    for length in LENGTHS:
        for name, cols, depth in SHAPES:
            sme_ms, sme_y = measure(sme, length, cols, depth)
            neon_ms, neon_y = measure(neon, length, cols, depth)
            row = {
                "name": name,
                "m": length,
                "n": cols,
                "k": depth,
                "sme_ms": sme_ms,
                "neon_ms": neon_ms,
                "ratio": neon_ms / sme_ms,
                "max_abs_sme_vs_neon": (sme_y.float() - neon_y.float()).abs().max().item(),
            }
            rows.append(row)
            print(json.dumps(row), flush=True)
    OUT.write_text(json.dumps({
        "workers": WORKERS,
        "threads": torch.get_num_threads(),
        "sme_lanes": 16,
        "instruction": "fmopa za.s, p/m, p/m, z.h, z.h",
        "rows": rows,
    }, indent=2) + "\n")
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
