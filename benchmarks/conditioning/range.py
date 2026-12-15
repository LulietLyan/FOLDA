"""Independent range test. Reuse the unmodified implementation and selection."""
import ctypes as ct
import json
import math
from pathlib import Path
import sys

import torch

import screen


FAMILIES = {
    "single": screen.Case(97, 8, 2048, 24, "aligned"),
    "merge": screen.Case(97, 8, 2048, 24, "aligned", 4),
    "multi": screen.Case(128, 64, 2048, 64, "aligned"),
    "random": screen.Case(128, 64, 2048, 64, "continuous"),
    "offgrid": screen.Case(93, 128, 4096, 64, "continuous", 64),
    "sparse": screen.Case(93, 128, 4096, 64, "sparse"),
}
BASE = screen.generate


def generate(case, seed, requests):
    if case.style not in ("continuous", "sparse"):
        return BASE(case, seed, requests)
    torch.manual_seed(seed)
    width, hidden, split = case.width, case.hidden, case.split or case.width
    basis = torch.randn(width, hidden) / math.sqrt(width)
    reader = torch.randn(hidden, case.outputs) / math.sqrt(hidden)
    batch = torch.randn(requests, case.rows, width)
    if case.style == "sparse":
        basis[-1] = 1.375 * basis[0] + case.delta * basis[-1]
        batch[:, :, 1:-1] *= case.delta
        batch[:, :, 0] = -1.375 * batch[:, :, -1]
    else:
        half = width // 2
        order = torch.randperm(half) + half
        scales = (torch.rand(half) + 0.5) * torch.sign(torch.randn(half))
        basis[order] = scales[:, None] * basis[:half] + case.delta * basis[order]
        batch[:, :, :half] = -batch[:, :, order] * scales
    return basis, reader, [(row[:, :split].contiguous(), row[:, split:].contiguous()) for row in batch]


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    lib = ct.CDLL(str(Path("kernel.so").resolve()))
    lib.run.argtypes = [ct.POINTER(screen.Call), ct.c_int]
    lib.run.restype = None
    assert lib.single_thread()
    seed = int(sys.argv[1])
    for name, spec in FAMILIES.items():
        for level in (4, 3, 2, 1):
            case = screen.Case(spec.rows, spec.width, spec.hidden, spec.outputs, spec.style, spec.split, 10.**(-level))
            result = screen.experiment(lib, case, seed, 8, 13, generator=generate)
            with Path("raw", f"{name}_{level}-{seed}.json").open("x") as output:
                json.dump(result, output, allow_nan=False, indent=1)
            print(name, level, result["choice"], [key for key, row in result["methods"].items() if row["valid"]], flush=True)
