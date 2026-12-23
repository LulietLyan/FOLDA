"""Paired fusion-subgraph timing for additive and composed GEMM prices."""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter_ns as now

import numpy as np
import torch
from torch import nn, fx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "compiler"))
from folda.arena import Device
from folda.graph_plan import CompileError, compile_graph, errors
from folda.price import gemm_model
from graph_trial import CASES, Residual, sample

SEEDS = (34031, 34057, 34061)
CALLS = 10000
WARM = 3
ROUNDS = 9
LIMIT_NS = 5_000_000_000
QWEN = (
    ("qheads-128-r4", 128, 2560, 8, 128, 4),
    ("qheads-128-full", 128, 2560, 8, 128, 8),
    ("qheads-512-r2", 512, 2560, 8, 128, 2),
    ("swiglu-128-r1", 128, 2560, 2, 9728, 1),
)


def fill(module, rng, rank):
    linears = [op for op in module.modules() if type(op) is nn.Linear]
    q, d, k = len(linears), linears[0].out_features, linears[0].in_features
    rows = sample(rng, (rank, d, k), 5) / 64
    for i, op in enumerate(linears):
        if i < rank:
            weight = rows[i]
        else:
            a, b = (i - rank) % rank, (i - rank + 1) % rank
            weight = rows[a] + rows[b] * (1 if i - rank < rank else -1)
            if i - rank >= rank:
                weight = weight + rows[a]
        op.weight.copy_(weight)
        if op.bias is not None:
            op.bias.copy_(sample(rng, (d,), 8) / 32)
    return module


class Heads(nn.Module):
    def __init__(self, k, q, d):
        super().__init__()
        self.ops = nn.ModuleList([nn.Linear(k, d) for _ in range(q)])
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(torch.cat([op(x) for op in self.ops], 1))


class SwiGLU(nn.Module):
    def __init__(self, k, d):
        super().__init__()
        self.gate = nn.Linear(k, d)
        self.up = nn.Linear(k, d)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.gate(x)) * self.up(x)


def graphs(rng):
    for spec in CASES:
        yield ("residual-%d-%d" % spec[:2], spec, Residual(spec, rng), spec[0], spec[1])
    for name, m, k, q, d, rank in QWEN:
        if name.startswith("swiglu"):
            module = fill(SwiGLU(k, d).eval(), rng, rank)
        else:
            module = fill(Heads(k, q, d).eval(), rng, rank)
        yield (name, (m, k, q, d, rank), module, m, k)


def inductor(gm, x):
    torch._dynamo.reset()
    compiled = torch.compile(gm, backend="inductor", fullgraph=True, dynamic=False)
    compiled(x)
    return lambda: compiled(x)


def timed(fn, warm=WARM, rounds=ROUNDS):
    for _ in range(warm):
        fn()
    started = now()
    samples = []
    for _ in range(rounds):
        t0 = now()
        fn()
        samples.append(now() - t0)
        if now() - started > LIMIT_NS:
            break
    return samples


def keys_of(program):
    return program.stats["attempts"][-1]["keys"]


def measure(name, spec, module, m, k, seed, device):
    rng = np.random.Generator(np.random.PCG64(seed))
    gm = fx.symbolic_trace(module.eval()).eval()
    validation, x = [sample(rng, (m, k), 23) for _ in range(2)]
    original = gm(x)
    reference = copy.deepcopy(gm).double()(x.double())
    additive = gemm_model(tile=device.tile, workers=device.workers, composed=False)
    composed = gemm_model(tile=device.tile, workers=device.workers, composed=True)
    programs = {
        "independent": compile_graph(gm, validation, device, composed, calls=CALLS,
                                     policy="independent"),
        "additive": compile_graph(gm, validation, device, additive, calls=CALLS),
        "composed": compile_graph(gm, validation, device, composed, calls=CALLS),
    }
    methods = {"torch": lambda: gm(x)}
    try:
        methods["inductor"] = inductor(copy.deepcopy(gm).eval(), x)
    except Exception as exc:
        methods["inductor"] = None
        inductor_error = str(exc)
    else:
        inductor_error = ""
    for key, program in programs.items():
        methods[key] = (lambda p=program: p(x))
    checked = {key: errors(fn(), original, reference)
               for key, fn in methods.items() if fn is not None}
    order = [key for key, fn in methods.items() if fn is not None]
    random = Random(seed)
    samples = {key: [] for key in order}
    for _ in range(ROUNDS):
        random.shuffle(order)
        for key in order:
            samples[key].extend(timed(methods[key], warm=1, rounds=1))
    medians = {key: median(values) for key, values in samples.items()}
    return dict(name=name, spec=list(spec) if not isinstance(spec, str) else spec,
                seed=seed, calls=CALLS, errors=checked, inductor_error=inductor_error,
                keys={key: keys_of(program) for key, program in programs.items()},
                same_plan=programs["additive"].stats["attempts"][-1]["keys"]
                == programs["composed"].stats["attempts"][-1]["keys"],
                ranks={key: program.stats["ranks"] for key, program in programs.items()},
                forward_ns=samples, median_ns=medians)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("requires assertions")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(34001)
    device = Device(sys.argv[1] if len(sys.argv) > 1 else "graph/native.so", workers=10)
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "fusion/data.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)
    print("torch", torch.__version__, "numpy", np.__version__,
          "tile", device.tile, "workers", device.workers, "sme", device.sme)
    with torch.inference_mode(), out.open("x") as handle:
        for seed in SEEDS:
            rng = np.random.Generator(np.random.PCG64(seed))
            for name, spec, module, m, k in graphs(rng):
                try:
                    row = measure(name, spec, module, m, k, seed, device)
                except (CompileError, ValueError, RuntimeError) as exc:
                    row = dict(name=name, seed=seed, error=str(exc),
                               stats=getattr(exc, "stats", None))
                print(json.dumps(row, separators=(",", ":"), allow_nan=False),
                      file=handle, flush=True)
                print(name, seed, row.get("same_plan"), row.get("median_ns"),
                      row.get("error", ""))
