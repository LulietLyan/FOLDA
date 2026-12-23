"""Low-rank fusion-block timing for Mirage-style operator panels."""
from __future__ import annotations

import copy
import ctypes
import ctypes.util
import json
import os
import sys
from collections import defaultdict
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
from triton_cpu_ops import run as triton_run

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
LORA = 16
TOKENS = (32, 64, 128, 512)
OPERATORS = (
    "GQA", "QKNorm", "RMSNorm", "LoRA", "GatedMLP", "nTrans",
    "SwiGLU", "GLU", "FFN residual", "LoRA-MLP", "GQA residual", "QKNorm residual",
)


def fill_lowrank(module, rng):
    families = defaultdict(list)
    for op in module.modules():
        if type(op) is nn.Linear:
            families[(op.in_features, op.out_features)].append(op)
    for (k, d), ops in families.items():
        for start in range(0, len(ops), 8):
            group = ops[start:start + 8]
            rank = 1 if len(group) == 1 else 2 if len(group) >= 4 else 1
            rows = sample(rng, (rank, d, k), 5) / 64
            for i, op in enumerate(group):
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
    for name, param in module.named_parameters():
        if name.endswith("norm.weight") or name.endswith("weight") and param.ndim == 1:
            param.copy_(1 + sample(rng, tuple(param.shape), 6) / 64)
    return module


class RMSNorm(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        scale = torch.rsqrt(torch.mean(x * x, dim=-1, keepdim=True) + 1e-5)
        return x * scale * self.weight


class Heads(nn.Module):
    def __init__(self, heads, d=HEAD_DIM, k=HIDDEN):
        super().__init__()
        self.ops = nn.ModuleList([nn.Linear(k, d) for _ in range(heads)])

    def forward(self, x):
        return torch.cat([op(x) for op in self.ops], 1)


def attend(q, k, v, heads, kv_heads, d):
    rep = heads // kv_heads
    scale = d ** -0.5
    out = []
    for h in range(heads):
        qh = q[:, h * d:(h + 1) * d]
        kh = k[:, (h // rep) * d:(h // rep + 1) * d]
        vh = v[:, (h // rep) * d:(h // rep + 1) * d]
        score = torch.matmul(qh, kh.transpose(0, 1).contiguous()) * scale
        out.append(torch.matmul(torch.softmax(score, dim=-1), vh))
    return torch.cat(out, 1)


class GQA(nn.Module):
    def __init__(self, qk_norm=False):
        super().__init__()
        self.q = Heads(HEADS)
        self.k = Heads(KV_HEADS)
        self.v = Heads(KV_HEADS)
        self.o = nn.Linear(HEADS * HEAD_DIM, HIDDEN)
        self.qn = RMSNorm(HEADS * HEAD_DIM) if qk_norm else None
        self.kn = RMSNorm(KV_HEADS * HEAD_DIM) if qk_norm else None

    def forward(self, x):
        q, k, v = self.q(x), self.k(x), self.v(x)
        if self.qn is not None:
            q, k = self.qn(q), self.kn(k)
        return self.o(attend(q, k, v, HEADS, KV_HEADS, HEAD_DIM))


class RMSLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = RMSNorm(HIDDEN)
        self.proj = nn.Linear(HIDDEN, HIDDEN)

    def forward(self, x):
        return self.proj(self.norm(x))


class LoRA(nn.Module):
    def __init__(self, k=HIDDEN, d=HIDDEN, r=LORA):
        super().__init__()
        self.base = nn.Linear(k, d)
        self.down = nn.Linear(k, r, bias=False)
        self.up = nn.Linear(r, d, bias=False)

    def forward(self, x):
        return self.base(x) + self.up(self.down(x))


class GatedMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(HIDDEN, FFN)
        self.up = nn.Linear(HIDDEN, FFN)
        self.down = nn.Linear(FFN, HIDDEN)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.down(self.act(self.gate(x)) * self.up(x))


class SwiGLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Linear(HIDDEN, FFN)
        self.up = nn.Linear(HIDDEN, FFN)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.act(self.gate(x)) * self.up(x)


class GLU(nn.Module):
    def __init__(self):
        super().__init__()
        self.val = nn.Linear(HIDDEN, FFN)
        self.gate = nn.Linear(HIDDEN, FFN)

    def forward(self, x):
        return self.val(x) * torch.sigmoid(self.gate(x))


class Residual(nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, x):
        return x + self.inner(x)


class NTrans(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1 = RMSNorm(HIDDEN)
        self.attn = GQA()
        self.n2 = RMSNorm(HIDDEN)
        self.mlp = GatedMLP()

    def forward(self, x):
        x = x + self.attn(self.n1(x))
        return x + self.mlp(self.n2(x))


class LoRAMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = LoRA(HIDDEN, FFN)
        self.up = LoRA(HIDDEN, FFN)
        self.down = LoRA(FFN, HIDDEN)
        self.act = nn.SiLU()

    def forward(self, x):
        return self.down(self.act(self.gate(x)) * self.up(x))


def build(name, rng):
    table = {
        "GQA": GQA,
        "QKNorm": lambda: GQA(qk_norm=True),
        "RMSNorm": RMSLinear,
        "LoRA": LoRA,
        "GatedMLP": GatedMLP,
        "nTrans": NTrans,
        "SwiGLU": SwiGLU,
        "GLU": GLU,
        "FFN residual": lambda: Residual(GatedMLP()),
        "LoRA-MLP": LoRAMLP,
        "GQA residual": lambda: Residual(GQA()),
        "QKNorm residual": lambda: Residual(GQA(qk_norm=True)),
    }
    module = fill_lowrank(table[name]().eval(), rng)
    for param in module.parameters():
        param.requires_grad_(False)
    return module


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


def accelerate_threading():
    path = ctypes.util.find_library("Accelerate")
    if not path:
        return None
    lib = ctypes.cdll.LoadLibrary(path)
    if not hasattr(lib, "BLASSetThreading"):
        return None
    lib.BLASSetThreading.argtypes = [ctypes.c_uint]
    lib.BLASSetThreading.restype = ctypes.c_int
    lib.BLASGetThreading.restype = ctypes.c_uint
    lib.BLASSetThreading(0)
    return int(lib.BLASGetThreading())


def measure(name, m, seed, device, skip_triton=False, dtype=torch.float32):
    rng = np.random.Generator(np.random.PCG64(seed))
    module = build(name, rng).to(dtype)
    gm = fx.symbolic_trace(module).eval()
    validation, x = [sample(rng, (m, HIDDEN), 23).to(dtype) for _ in range(2)]
    original = gm(x)
    reference = copy.deepcopy(gm).double()(x.double())
    composed = gemm_model(tile=device.tile, workers=device.workers, composed=True)
    programs = {
        "independent": compile_graph(gm, validation, device, composed, calls=CALLS,
                                     policy="independent"),
        "folda": compile_graph(gm, validation, device, composed, calls=CALLS),
    }
    methods = {"torch": lambda: gm(x)}
    try:
        methods["inductor"] = inductor(copy.deepcopy(gm).eval(), x)
    except Exception as exc:
        methods["inductor"] = None
        inductor_error = str(exc)
    else:
        inductor_error = ""
    if skip_triton:
        triton_error = "skipped"
    else:
        try:
            probe = triton_run(name, module, x)
            triton_err = errors(probe, original, reference)
            if max(triton_err) >= 1e-3:
                raise RuntimeError(f"triton numerical error {max(triton_err)}")
            methods["triton"] = lambda: triton_run(name, module, x)
            triton_error = ""
        except Exception as exc:
            methods["triton"] = None
            triton_error = str(exc)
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
    return dict(name=name, m=m, seed=seed, calls=CALLS, errors=checked,
                inductor_error=inductor_error, triton_error=triton_error,
                keys={key: keys_of(program) for key, program in programs.items()},
                ranks={key: program.stats["ranks"] for key, program in programs.items()},
                forward_ns=samples, median_ns=medians)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("requires assertions")
    torch.manual_seed(34001)
    device = Device(sys.argv[1] if len(sys.argv) > 1 else "graph/native.so", workers=10)
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "fusion/blocks.jsonl")
    mode = sys.argv[3] if len(sys.argv) > 3 else "run"
    half = mode.startswith("fp16")
    skip_triton = half or mode in ("mt", "mt-probe")
    dtype = torch.float16 if half else torch.float32
    if not skip_triton:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    blas = accelerate_threading()
    out.parent.mkdir(parents=True, exist_ok=True)
    print("torch", torch.__version__, "numpy", np.__version__,
          "tile", device.tile, "workers", device.workers, "sme", device.sme,
          "torch_threads", torch.get_num_threads(),
          "veclib", os.environ.get("VECLIB_MAXIMUM_THREADS"),
          "omp", os.environ.get("OMP_NUM_THREADS"),
          "blas_threading", blas, "skip_triton", skip_triton)
    if mode in ("probe", "mt-probe", "fp16-probe"):
        seeds, tokens = SEEDS[:1], TOKENS[:1]
    elif mode[:1].isdigit():
        seeds, tokens = SEEDS, tuple(int(item) for item in mode.split(","))
    else:
        seeds, tokens = SEEDS, TOKENS
    with torch.inference_mode(), out.open("x") as handle:
        for seed in seeds:
            for name in OPERATORS:
                for m in tokens:
                    try:
                        row = measure(name, m, seed, device, skip_triton=skip_triton, dtype=dtype)
                    except (CompileError, ValueError, RuntimeError) as exc:
                        row = dict(name=name, m=m, seed=seed, error=str(exc),
                                   stats=getattr(exc, "stats", None))
                    print(json.dumps(row, separators=(",", ":"), allow_nan=False),
                          file=handle, flush=True)
                    print(name, m, seed, row.get("median_ns"), row.get("ranks"),
                          row.get("error", ""), row.get("inductor_error", ""),
                          row.get("triton_error", ""))
