import ctypes as ct
from dataclasses import asdict
import json
import math
from pathlib import Path
import platform
import random
import statistics
import sys
from time import perf_counter_ns as clock

import torch

if not Path(__file__).with_name("forms.py").exists():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "compiler" / "folda"))
from forms import Graph, choose, enumerate_plans


def cases(machine):
    if machine == "Darwin":
        return dict(chain=Graph(256, 1024, 4096, 64), norm=Graph(256, 1024, 4096, 64, rms=True),
                    cross=Graph(128, 256, 2048, 64, 64), branch=Graph(128, 256, 2048, 64, 64, rectify=True),
                    narrow=Graph(128, 384, 128, 64, rms=True))
    return dict(chain=Graph(96, 192, 1536, 48), norm=Graph(96, 192, 1536, 48, rms=True),
                cross=Graph(128, 256, 1024, 64, 64), branch=Graph(128, 256, 1024, 64, 64, rectify=True),
                narrow=Graph(96, 256, 96, 48, rms=True), reverse=Graph(96, 64, 1024, 48, 256),
                tail=Graph(81, 127, 769, 37, 83, rectify=True))


def inputs(graph, seed):
    torch.manual_seed(seed)
    return {name: torch.randn(rows, cols) / (math.sqrt(rows) if name in FIXED else 1.)
            for name, (rows, cols) in graph.shapes().items()}


def original(graph, data):
    hidden = data["source"] @ data["basis"]
    if graph.rms:
        hidden = hidden * torch.rsqrt((hidden * hidden).mean(dim=1, keepdim=True) + 1.e-6)
    projected = (torch.relu(hidden) if graph.rectify else hidden) @ data["reader"]
    if graph.partner is not None:
        partner = data["other"] @ data["second"]
        projected = projected * ((hidden * partner).sum(dim=1, keepdim=True) / math.sqrt(graph.hidden))
    return projected


def handwritten(graph, data):
    basis, reader, source = data["basis"], data["reader"], data["source"]
    linear = reader if graph.rectify else basis @ reader
    if graph.partner is None and not graph.rms:
        return lambda: source @ linear
    metric = basis @ (basis if graph.rms else data["second"]).T
    other = source if graph.rms else data["other"]
    if not graph.rectify:
        packed = torch.cat((linear, metric), dim=1)

    def run():
        if graph.rectify:
            value, partial = torch.relu(source @ basis) @ reader, source @ metric
        else:
            both = source @ packed
            value, partial = both[:, :graph.outputs], both[:, graph.outputs:]
        dot = (partial * other).sum(dim=1, keepdim=True)
        scale = torch.rsqrt(dot / graph.hidden + 1.e-6) if graph.rms else dot / math.sqrt(graph.hidden)
        return value * scale

    return run


FIXED = ("basis", "second", "reader")
OPS = ("mm", "mmt", "rms", "gate", "scale", "relu", "concat")


class Command(ct.Structure):
    _fields_ = [(name, ct.c_void_p) for name in ("left", "right", "result")] + [
        (name, ct.c_int) for name in ("op", "cols", "inner", "lstride", "rstride", "stride",
                                      "lhs_rows", "rhs_rows", "out_rows")]


def backend():
    library = ct.CDLL(str(Path("bridge.so").resolve()))
    library.execute.argtypes = [ct.POINTER(Command)] + [ct.c_int] * 4
    library.execute.restype = None
    if platform.system() == "Linux":
        library.sample.argtypes = library.execute.argtypes + [ct.c_int] * 3 + [ct.POINTER(ct.c_uint64)]
    assert library.single_thread()
    return library


class Program:
    def __init__(self, library, graph, plan, data):
        self.library = library
        buffers, self.guards = dict(data), []
        self.buffers = buffers
        self.prep = []
        online = []
        for static, sequence in [(True, plan.prepare), (False, plan.execute)]:
            for op, lhs, rhs, result in sequence:
                left = buffers[lhs]
                right = buffers[rhs or lhs]
                cols = dict(mm=right.size(1), mmt=right.size(0), gate=1, rms=1,
                            concat=left.size(1) + right.size(1)).get(op, left.size(1))
                rows = left.size(0) if static else graph.rows if result == "output" else plan.block
                storage = torch.full((rows * cols + 32,), float("nan"))
                self.guards.append(storage[-32:])
                target = buffers[result] = storage[:-32].view(rows, cols)
                if result == "both":
                    buffers["projected"] = target[:, :graph.outputs]
                    buffers["partial"] = target[:, graph.outputs:]
                command = Command(left.data_ptr(), right.data_ptr(), target.data_ptr(), OPS.index(op),
                                  cols, left.size(1), left.stride(0), right.stride(0), cols,
                                  left.stride(0) if lhs in ("source", "other") else 0,
                                  right.stride(0) if rhs in ("source", "other") else 0,
                                  cols if result == "output" else 0)
                if static:
                    self.prep.append(((Command * 1)(command), 1, rows, rows, graph.hidden))
                else:
                    online.append(command)
        self.args = ((Command * len(online))(*online), len(online), graph.rows, plan.block, graph.hidden)

    def prepare(self):
        for params in self.prep:
            self.library.execute(*params)

    def __call__(self):
        self.library.execute(*self.args)
        return self.buffers["output"]

    def sample(self, events):
        readings = {}
        self()
        for name, (kind, event) in events.items():
            counts = (ct.c_uint64 * 3)()
            status = self.library.sample(*self.args, 5, kind, event, counts)
            readings[name] = [status, *counts]
        return readings


def pmu():
    root = Path("/sys/bus/event_source/devices/armv8_pmuv3_0")
    events = dict(cycles=(0, 0), instructions=(0, 1))
    if root.exists():
        for alias in ("l1d_cache", "l1d_cache_refill", "l2d_cache", "l2d_cache_refill",
                      "l1d_tlb_refill", "stall_backend", "ll_cache_rd", "ll_cache_miss_rd"):
            entry = root / "events" / alias
            if entry.exists():
                events[alias] = int((root / "type").read_text()), int(entry.read_text().split("=")[1], 0)
    return events


def check(result, reference, baseline):
    assert result.dtype == torch.float32 and result.shape == reference.shape
    finite = bool(torch.isfinite(result).all())
    errors = [float((result.double() - target).abs().max()) if finite else None
              for target in (reference, baseline)]
    return dict(errors=errors, valid=finite and max(errors) < 1.e-4)


def timed(function):
    start = clock()
    result = function()
    return clock() - start, result


def trial(library, name, graph, seed):
    data = inputs(graph, seed)
    reference = original(graph, {key: value.double() for key, value in data.items()})
    baseline = original(graph, data)
    start = clock()
    plans = list(enumerate_plans(graph, reassociate=True, immutable=FIXED, tiles=(64,)))
    auto = choose(plans, 1024)
    planning = clock() - start
    events = pmu() if platform.system() == "Linux" else {}
    log = dict(name=name, seed=seed, graph=asdict(graph), plan_ns=planning, auto=auto.name,
               single=choose(plans, 1).name, events=events, methods={}, order=[])
    methods = log["methods"]
    functions = {}
    for plan in plans:
        binding, program = timed(lambda: Program(library, graph, plan, data))
        functions[plan.name] = program
        setup = [timed(program.prepare)[0] for repeat in range(3)] if plan.prepare else [0]
        methods[plan.name] = dict(plan=asdict(plan), setup_ns=setup, bind_ns=binding)
    functions["eager"] = lambda: original(graph, data)
    preparation, functions["hand"] = timed(lambda: handwritten(graph, data))
    methods["hand"], methods["eager"] = dict(setup_ns=[preparation]), dict(setup_ns=[0])
    for method, run in functions.items():
        first = run().clone()
        record = methods[method]
        record.update(check(first, reference, baseline))
        record.update(ns=[], repeat_equal=torch.equal(first.view(torch.int32), run().view(torch.int32)))
    order = list(functions)
    randomizer = random.Random(seed)
    for repeat in range(11):
        randomizer.shuffle(order)
        log["order"].append(order.copy())
        for method in order:
            elapsed, result = timed(functions[method])
            methods[method]["ns"].append(elapsed)
    for method, run in functions.items():
        record = methods[method]
        if events and isinstance(run, Program) and record["plan"]["block"] == graph.rows:
            record["counters"] = run.sample(events)
        if isinstance(run, Program):
            assert all(bool(guard.isnan().all()) for guard in run.guards)
            run.buffers["output"].fill_(float("nan"))
        record["post"] = check(run(), reference, baseline)
    print(name, auto.name, len(methods), "rejected",
          [key for key, rec in methods.items() if not rec["valid"] or not rec["post"]["valid"]], flush=True)
    return log


def main(seed):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    machine = platform.system()
    print(machine, torch.__version__, seed, torch.get_num_threads(), flush=True)
    library = backend()
    for name, graph in cases(machine).items():
        with Path("raw", f"{name}-{seed}.json").open("x") as output:
            json.dump(trial(library, name, graph, seed), output, indent=1, allow_nan=False)


if __name__ == "__main__":
    main(int(sys.argv[1]))
