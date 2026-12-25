#!/usr/bin/env python3
"""Stage timing for FP16 fusion blocks on the measured execution path."""
from __future__ import annotations

import copy
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter_ns as now

import numpy as np
import torch
from torch import fx
from torch.profiler import ProfilerActivity, profile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "compiler"))
sys.path.insert(0, str(ROOT / "experiments" / "native"))
from folda.arena import Device
from folda.graph_plan import CompileError, compile_graph
from folda.price import gemm_model
from fusion_blocks import CALLS, HIDDEN, OPERATORS, SEEDS, TOKENS, build, inductor
from graph_trial import sample

WARM = 2
ROUNDS = 5
STAGES = {
    "GQA": ("Projections", "Attention", "Output"),
    "QKNorm": ("Projections", "QK norm", "Attention", "Output"),
    "RMSNorm": ("Norm", "Projection"),
    "LoRA": ("Base", "Adapter"),
    "GatedMLP": ("Projections", "Activation", "Down"),
    "nTrans": ("Norm", "Attention", "MLP", "Residual"),
    "SwiGLU": ("Projections", "Activation"),
    "GLU": ("Projections", "Activation"),
    "FFN residual": ("Projections", "Activation", "Down", "Residual"),
    "LoRA-MLP": ("Gate", "Up", "Activation", "Down"),
    "GQA residual": ("Projections", "Attention", "Output", "Residual"),
    "QKNorm residual": ("Projections", "QK norm", "Attention", "Output", "Residual"),
}
METHODS = ("torch", "inductor", "independent", "folda")


def target_of(node):
    return str(node.target)


def is_bank(node):
    return node.op == "call_module" and target_of(node).startswith("_folda_bank_")


def is_linear_module(node):
    if node.op != "call_module":
        return False
    name = target_of(node)
    leaf = name.split(".")[-1]
    return (
        is_bank(node)
        or ".ops." in name
        or leaf in {"base", "down", "up", "gate", "proj", "val", "o"}
    )


def is_attention_op(node):
    target = target_of(node)
    return any(token in target for token in ("matmul", "softmax", "transpose", "contiguous"))


def is_norm_op(node):
    target = target_of(node)
    return any(token in target for token in ("mean", "rsqrt"))


def is_fn(node, name):
    return node.op == "call_function" and getattr(node.target, "__name__", "") == name


def is_output_module(node, state):
    target = target_of(node)
    if node.op == "call_module" and (target == "o" or target.endswith(".o")):
        return True
    return is_bank(node) and target == state.get("out_bank")


def follow_lora_output(node):
    seen = set()
    stack = [node]
    while stack:
        current = stack.pop()
        if current in seen:
            continue
        seen.add(current)
        if current.op == "call_module" and str(current.target).endswith("act"):
            return "Gate"
        if is_fn(current, "mul"):
            return "Up"
        stack.extend(current.users)
    return "Down"


def lora_mlp_bank_split(node):
    if not is_bank(node):
        return None
    weights = defaultdict(float)
    for user in node.users:
        if user.op == "call_function" and getattr(user.target, "__name__", "") == "getitem":
            weights[follow_lora_output(user)] += 1.0
    if len(weights) < 2:
        return None
    total = sum(weights.values())
    return {stage: value / total for stage, value in weights.items()}


def classify(name, node, state):
    target = target_of(node)
    stages = STAGES[name]
    if node.op in ("placeholder", "get_attr"):
        return state.setdefault("stage", stages[0])

    if name == "nTrans":
        state.setdefault("stage", "Norm")
        if not state.get("seen_attn") and (
            is_linear_module(node) or is_attention_op(node) or is_output_module(node, state)
        ):
            state["stage"] = "Attention"
            state["seen_attn"] = True
        elif is_fn(node, "add") and state.get("seen_attn"):
            state["stage"] = "Residual"
            state["residuals"] = state.get("residuals", 0) + 1
        elif state.get("residuals", 0) >= 1 and (
            is_norm_op(node) or is_fn(node, "mul") or is_fn(node, "add")
        ) and state.get("stage") != "MLP":
            state["stage"] = "Norm"
        elif state.get("residuals", 0) >= 1 and (
            is_linear_module(node) or target.endswith("act") or is_fn(node, "mul")
        ):
            state["stage"] = "MLP"
        return state["stage"]

    if name in ("GQA", "QKNorm", "GQA residual", "QKNorm residual"):
        state.setdefault("stage", "Projections")
        if is_attention_op(node):
            state["stage"] = "Attention"
            state["seen_attn"] = True
        elif (
            "QKNorm" in name
            and state.get("seen_proj")
            and not state.get("seen_attn")
            and (is_norm_op(node) or is_fn(node, "mul") or is_fn(node, "add"))
        ):
            state["stage"] = "QK norm"
        elif state.get("seen_attn") and is_output_module(node, state):
            state["stage"] = "Output"
        elif is_fn(node, "add") and name.endswith("residual") and state.get("stage") == "Output":
            state["stage"] = "Residual"
        if is_linear_module(node) and not state.get("seen_attn"):
            state["seen_proj"] = True
            state["stage"] = "Projections"
        return state["stage"]

    if name == "RMSNorm":
        state["stage"] = "Projection" if is_linear_module(node) else state.get("stage", "Norm")
        return state["stage"]

    if name == "LoRA":
        if (node.op == "call_module" and target.endswith("base")) or (
            is_bank(node) and not state.get("seen_base")
        ):
            state["seen_base"] = True
            state["stage"] = "Base"
        elif is_linear_module(node) or is_fn(node, "add"):
            state["stage"] = "Adapter"
        else:
            state.setdefault("stage", "Base")
        return state["stage"]

    if name in ("GatedMLP", "FFN residual", "SwiGLU", "GLU"):
        state.setdefault("stage", "Projections")
        leaf = target.split(".")[-1]
        if target.endswith("act") or "sigmoid" in target or is_fn(node, "sigmoid"):
            state["stage"] = "Activation"
        elif is_fn(node, "mul"):
            state["stage"] = "Activation"
            state["gated"] = True
        elif is_fn(node, "add") and name == "FFN residual":
            state["stage"] = "Residual"
        elif "Down" in stages and (
            leaf == "down" or (is_bank(node) and state.get("gated"))
        ):
            state["stage"] = "Down"
        elif is_linear_module(node) and state.get("stage") != "Down":
            # The up/value projection can sit after SiLU in the traced graph.
            state["stage"] = "Projections"
        return state["stage"]

    if name == "LoRA-MLP":
        state.setdefault("stage", "Gate")
        if node.op == "call_module" and target.startswith("gate"):
            state["stage"] = "Gate"
        elif node.op == "call_module" and target.startswith("up."):
            state["stage"] = "Up"
        elif node.op == "call_module" and target.startswith("down"):
            state["stage"] = "Down"
        elif target.endswith("act"):
            state["stage"] = "Activation"
            state["seen_act"] = True
        elif is_fn(node, "mul"):
            state["stage"] = "Activation"
            state["seen_mul"] = True
        elif is_bank(node):
            if state.get("seen_mul"):
                state["stage"] = "Down"
            elif state.get("seen_act"):
                state["stage"] = "Up"
            else:
                state["stage"] = "Gate"
        return state["stage"]

    return stages[0]


def fetch_attr(gm, target):
    value = gm
    for atom in str(target).split("."):
        value = getattr(value, atom)
    return value


def prepare_banks(name, gm):
    banks = [node.target for node in gm.graph.nodes if is_bank(node)]
    out_bank = None
    if name in ("GQA", "QKNorm", "GQA residual", "QKNorm residual") and banks:
        out_bank = banks[-1] if name != "nTrans" else None
    if name == "nTrans" and len(banks) >= 7:
        out_bank = banks[6]
    return out_bank


def walk(name, gm, x, timed):
    env = {}
    totals = defaultdict(int)
    state = {"out_bank": prepare_banks(name, gm)}
    current = None
    started = now()
    result = None
    for node in gm.graph.nodes:
        split = lora_mlp_bank_split(node) if name == "LoRA-MLP" else None
        stage = classify(name, node, state)
        if timed and split is None and stage != current:
            if current is not None:
                totals[current] += now() - started
            current = stage
            started = now()
        elif timed and split is not None and current is not None:
            totals[current] += now() - started
            current = None
        args = fx.node.map_arg(node.args, lambda item: env[item])
        kwargs = fx.node.map_arg(node.kwargs, lambda item: env[item])
        bank_started = now() if timed and split is not None else None
        if node.op == "placeholder":
            env[node] = x
        elif node.op == "get_attr":
            env[node] = fetch_attr(gm, node.target)
        elif node.op == "call_module":
            env[node] = gm.get_submodule(node.target)(*args, **kwargs)
        elif node.op == "call_method":
            env[node] = getattr(args[0], node.target)(*args[1:], **kwargs)
        elif node.op == "call_function":
            env[node] = node.target(*args, **kwargs)
        elif node.op == "output":
            result = args[0]
            env[node] = result
        else:
            raise RuntimeError(f"unsupported node {node.op}")
        if timed and split is not None:
            elapsed = now() - bank_started
            for part, weight in split.items():
                totals[part] += elapsed * weight
            started = now()
            current = None
    if timed and current is not None:
        totals[current] += now() - started
    return result, dict(totals)


def shape_text(event):
    shapes = getattr(event, "input_shapes", None)
    return "" if shapes is None else str(shapes)


def inductor_stage(name, event, state):
    text = shape_text(event)
    op = event.name
    stages = STAGES[name]
    gemm = "aten::addmm" in op or "aten::mm" in op or "aten::linear" in op

    if name == "nTrans":
        state.setdefault("stage", "Norm")
        if "aten::mm" in op and "[128," in text:
            state["stage"] = "Attention"
            state["seen_attn"] = True
        elif gemm and "[2560, 128]" in text:
            state["stage"] = "Attention"
            state["seen_attn"] = True
        elif gemm and "[4096, 2560]" in text:
            state["stage"] = "Attention"
            state["attn_done"] = True
        elif state.get("attn_done") and gemm and (
            "[2560, 9728]" in text or "[9728, 2560]" in text
        ):
            state["stage"] = "MLP"
        return state["stage"]

    if name in ("GQA", "QKNorm", "GQA residual", "QKNorm residual"):
        state.setdefault("stage", "Projections")
        if "aten::mm" in op and "[128," in text:
            state["stage"] = "Attention"
            state["seen_attn"] = True
        elif state.get("seen_attn") and gemm and "[4096, 2560]" in text:
            state["stage"] = "Output"
        return state["stage"]

    if name == "RMSNorm":
        if gemm:
            state["stage"] = "Projection"
        else:
            state.setdefault("stage", "Norm")
        return state["stage"]

    if name == "LoRA":
        if not state.get("adapter") and "[2560, 2560]" in text:
            state["stage"] = "Base"
        elif gemm or "aten::mm" in op:
            state["adapter"] = True
            state["stage"] = "Adapter"
        else:
            state.setdefault("stage", "Base")
        return state["stage"]

    if name in ("SwiGLU", "GLU"):
        state.setdefault("stage", "Projections")
        if "silu" in op or "sigmoid" in op or op == "aten::mul":
            state["stage"] = "Activation"
        return state["stage"]

    if name in ("GatedMLP", "FFN residual"):
        state.setdefault("stage", "Projections")
        if "silu" in op or op == "aten::mul":
            state["stage"] = "Activation"
        elif gemm and "[9728, 2560]" in text:
            state["stage"] = "Down"
        return state["stage"]

    if name == "LoRA-MLP":
        state.setdefault("stage", "Gate")
        if gemm and "[9728, 2560]" in text:
            state["stage"] = "Down"
        elif gemm and "[16, 2560]" in text:
            state["stage"] = "Down"
        elif gemm and state.get("stage") != "Down":
            # Gate and up projections share the 9728 width. The second
            # 2560->9728 base GEMM starts the up branch.
            if "[2560, 9728]" in text:
                state["wide"] = state.get("wide", 0) + 1
                state["stage"] = "Gate" if state["wide"] == 1 else "Up"
            elif state.get("wide", 0) >= 2:
                state["stage"] = "Up"
            else:
                state["stage"] = "Gate"
        return state["stage"]

    return stages[0]


def profile_inductor(name, fn):
    with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
        fn()
    totals = defaultdict(int)
    state = {}
    events = sorted(prof.events(), key=lambda event: event.time_range.start)
    for event in events:
        if not str(event.name).startswith("aten::"):
            continue
        stage = inductor_stage(name, event, state)
        self_us = getattr(event, "self_cpu_time_total", None)
        if self_us is None:
            elapsed = int(event.time_range.end - event.time_range.start)
        else:
            elapsed = int(self_us * 1000)
        totals[stage] += elapsed
    return dict(totals)


def median_stages(samples, stages):
    out = {}
    for stage in stages:
        values = [row.get(stage, 0) for row in samples]
        out[stage] = int(median(values))
    other = [sum(value for key, value in row.items() if key not in stages) for row in samples]
    if any(other):
        out["Other"] = int(median(other))
    return out


def load_published(path):
    table = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        table[(row["name"], row["m"], row["seed"])] = row["median_ns"]
    return table


def measure(name, m, seed, device, published):
    rng = np.random.Generator(np.random.PCG64(seed))
    module = build(name, rng).to(torch.float16).eval()
    gm = fx.symbolic_trace(module).eval()
    validation, x = [sample(rng, (m, HIDDEN), 23).to(torch.float16) for _ in range(2)]
    composed = gemm_model(tile=device.tile, workers=device.workers, composed=True)
    programs = {
        "independent": compile_graph(
            gm, validation, device, composed, calls=CALLS, policy="independent",
        ),
        "folda": compile_graph(gm, validation, device, composed, calls=CALLS),
    }
    compiled = inductor(copy.deepcopy(gm).eval(), x)
    graphs = {
        "torch": gm,
        "independent": programs["independent"]._gm,
        "folda": programs["folda"]._gm,
    }
    for graph in graphs.values():
        walk(name, graph, x, False)
    compiled()
    samples = {method: [] for method in METHODS}
    for _ in range(ROUNDS):
        for method, graph in graphs.items():
            _result, stages = walk(name, graph, x, True)
            samples[method].append(stages)
        samples["inductor"].append(profile_inductor(name, compiled))
    profiled = {
        method: median_stages(samples[method], STAGES[name]) for method in METHODS
    }
    scaled = {}
    for method in METHODS:
        raw = profiled[method]
        total = sum(raw.values())
        if total <= 0:
            raise RuntimeError(f"empty stage profile {name} {m} {seed} {method}")
        scale = published[method] / total
        scaled[method] = {stage: raw[stage] * scale for stage in raw}
        scaled[method]["total"] = published[method]
    return {
        "name": name,
        "m": m,
        "seed": seed,
        "stages": list(STAGES[name]),
        "profile_ns": profiled,
        "median_ns": scaled,
        "published_ns": published,
    }


def main():
    if not __debug__:
        raise RuntimeError("requires assertions")
    device = Device(sys.argv[1], workers=10)
    out = Path(sys.argv[2])
    published_path = Path(sys.argv[3])
    mode = sys.argv[4] if len(sys.argv) > 4 else "run"
    published = load_published(published_path)
    if mode == "probe":
        cases = [(name, 32, SEEDS[0]) for name in OPERATORS]
    else:
        cases = [(name, m, seed) for seed in SEEDS for name in OPERATORS for m in TOKENS]
    out.parent.mkdir(parents=True, exist_ok=True)
    print("torch", torch.__version__, "workers", device.workers,
          "threads", torch.get_num_threads(), "cases", len(cases), flush=True)
    with torch.inference_mode(), out.open("x") as handle:
        for name, m, seed in cases:
            try:
                row = measure(name, m, seed, device, published[(name, m, seed)])
            except (CompileError, ValueError, RuntimeError, KeyError) as exc:
                row = {"name": name, "m": m, "seed": seed, "error": str(exc)}
            print(json.dumps(row, separators=(",", ":"), allow_nan=False),
                  file=handle, flush=True)
            summary = row.get("median_ns", {}).get("folda", row.get("error"))
            print(name, m, seed, summary, flush=True)


if __name__ == "__main__":
    main()
