"""Mirage-style fusion-operator timing on Qwen3-4B subgraphs."""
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
from graph_trial import sample

SEEDS = (34031, 34057, 34061)
CALLS = 10000
WARM = 3
ROUNDS = 9
LIMIT_NS = 5_000_000_000
HIDDEN = 2560
HEADS = 32
KV_HEADS = 8
HEAD_DIM = 128
FFN = 9728
TOKENS = (1, 128, 512)
OPERATORS = ("Q", "QKV", "O residual", "SwiGLU", "FFN", "FFN residual")


def fill(module, rng):
    for op in module.modules():
        if type(op) is nn.Linear:
            op.weight.copy_(sample(rng, tuple(op.weight.shape), 5) / 64)
            if op.bias is not None:
                op.bias.copy_(sample(rng, (op.out_features,), 8) / 32)
    return module


class Heads(nn.Module):
    def __init__(self, k, heads, d):
        super().__init__()
        self.ops = nn.ModuleList([nn.Linear(k, d) for _ in range(heads)])

    def forward(self, x):
        return torch.cat([op(x) for op in self.ops], 1)


class QKV(nn.Module):
    def __init__(self):
        super().__init__()
        self.q = nn.ModuleList([nn.Linear(HIDDEN, HEAD_DIM) for _ in range(HEADS)])
        self.k = nn.ModuleList([nn.Linear(HIDDEN, HEAD_DIM) for _ in range(KV_HEADS)])
        self.v = nn.ModuleList([nn.Linear(HIDDEN, HEAD_DIM) for _ in range(KV_HEADS)])

    def forward(self, x):
        return torch.cat([op(x) for op in (*self.q, *self.k, *self.v)], 1)


class OResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.o = nn.Linear(HEADS * HEAD_DIM, HIDDEN)

    def forward(self, y, x):
        return self.o(y) + x


class SwiGLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(HIDDEN, FFN)
        self.up = nn.Linear(HIDDEN, FFN)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.gate(x)) * self.up(x)


class FFNBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(HIDDEN, FFN)
        self.up = nn.Linear(HIDDEN, FFN)
        self.down = nn.Linear(FFN, HIDDEN)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.down(self.act(self.gate(x)) * self.up(x))


class FFNResidual(nn.Module):
    def __init__(self):
        super().__init__()
        self.ffn = FFNBlock()

    def forward(self, x):
        return x + self.ffn(x)


def build(name, rng):
    if name == "Q":
        return fill(Heads(HIDDEN, HEADS, HEAD_DIM).eval(), rng)
    if name == "QKV":
        return fill(QKV().eval(), rng)
    if name == "O residual":
        return fill(OResidual().eval(), rng)
    if name == "SwiGLU":
        return fill(SwiGLU().eval(), rng)
    if name == "FFN":
        return fill(FFNBlock().eval(), rng)
    if name == "FFN residual":
        return fill(FFNResidual().eval(), rng)
    raise ValueError(name)


def inputs_for(name, m, rng):
    x = sample(rng, (m, HIDDEN), 23)
    if name == "O residual":
        y = sample(rng, (m, HEADS * HEAD_DIM), 23)
        return (y, x)
    return (x,)


def inductor(gm, xs):
    torch._dynamo.reset()
    compiled = torch.compile(gm, backend="inductor", fullgraph=True, dynamic=False)
    compiled(*xs)
    return lambda: compiled(*xs)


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


def measure(name, m, seed, device):
    rng = np.random.Generator(np.random.PCG64(seed))
    module = build(name, rng)
    gm = fx.symbolic_trace(module.eval()).eval()
    validation = inputs_for(name, m, rng)
    xs = inputs_for(name, m, rng)
    original = gm(*xs)
    reference = copy.deepcopy(gm).double()(*(t.double() for t in xs))
    composed = gemm_model(tile=device.tile, workers=device.workers, composed=True)
    programs = {
        "independent": compile_graph(gm, validation, device, composed, calls=CALLS,
                                     policy="independent"),
        "folda": compile_graph(gm, validation, device, composed, calls=CALLS),
    }
    methods = {"torch": lambda: gm(*xs)}
    try:
        methods["inductor"] = inductor(copy.deepcopy(gm).eval(), xs)
    except Exception as exc:
        methods["inductor"] = None
        inductor_error = str(exc)
    else:
        inductor_error = ""
    for key, program in programs.items():
        methods[key] = (lambda p=program: p(*xs))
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
    return dict(name=name, m=m, seed=seed, calls=CALLS, errors=checked,
                inductor_error=inductor_error,
                keys={key: keys_of(program) for key, program in programs.items()},
                ranks={key: program.stats["ranks"] for key, program in programs.items()},
                forward_ns=samples, median_ns=medians)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("requires assertions")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(34001)
    device = Device(sys.argv[1] if len(sys.argv) > 1 else "graph/native.so", workers=10)
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "fusion/ops.jsonl")
    probe = len(sys.argv) > 3 and sys.argv[3] == "probe"
    out.parent.mkdir(parents=True, exist_ok=True)
    print("torch", torch.__version__, "numpy", np.__version__,
          "tile", device.tile, "workers", device.workers, "sme", device.sme)
    seeds = SEEDS[:1] if probe else SEEDS
    tokens = TOKENS[:1] if probe else TOKENS
    names = OPERATORS
    with torch.inference_mode(), out.open("x") as handle:
        for seed in seeds:
            for name in names:
                for m in tokens:
                    try:
                        row = measure(name, m, seed, device)
                    except (CompileError, ValueError, RuntimeError) as exc:
                        row = dict(name=name, m=m, seed=seed, error=str(exc),
                                   stats=getattr(exc, "stats", None))
                    print(json.dumps(row, separators=(",", ":"), allow_nan=False),
                          file=handle, flush=True)
                    print(name, m, seed, row.get("median_ns"), row.get("error", ""),
                          row.get("inductor_error", ""))
