import ctypes as ct
import json
from pathlib import Path
import platform
import random
import traceback

import torch
import torch._inductor.config as config

from bench import (Command, FIXED, Program, backend, cases, check, choose, enumerate_plans,
                   inputs, original, timed)


class Region(torch.nn.Module):
    def __init__(self, graph, data):
        super().__init__()
        self.graph_spec = graph
        for name in FIXED:
            if name in data:
                self.register_buffer(name, data[name])

    def forward(self, source, other):
        data = dict(source=source, basis=self.basis, reader=self.reader)
        if self.graph_spec.partner is not None:
            data.update(other=other, second=self.second)
        return original(self.graph_spec, data)


def control(library, graph, name, seed):
    data = inputs(graph, seed)
    reference = original(graph, {key: value.double() for key, value in data.items()})
    baseline = original(graph, data)
    plan = choose(enumerate_plans(graph, reassociate=True, immutable=FIXED, tiles=(64,)), 1024)
    program = Program(library, graph, plan, data)
    program.prepare()
    mode = dict(fold_none=0, fold_left_joined=1 if graph.rms else 2, keep_left=3,
                keep_direct=4, fold_right=5)[plan.name]
    args = (program.args[0], mode, graph.rows, graph.hidden, graph.outputs)

    def manual():
        library.manual(*args)
        return program.buffers["output"]

    result = dict(seed=seed, name=name, choice=plan.name, methods={})
    functions = dict(automatic=program, manual=manual)
    torch._dynamo.reset()
    module = Region(graph, data).eval()
    trial_inputs = (data["source"], data.get("other"))
    wrapped, compiled = timed(lambda: torch.compile(module, backend="inductor", fullgraph=True, dynamic=False))
    try:
        cold, first = timed(lambda: compiled(*trial_inputs))
        result.update(wrap_ns=wrapped, first_ns=cold, compiled_check=check(first, reference, baseline))
        functions["inductor"] = lambda: compiled(*trial_inputs)
    except Exception as exc:
        result["failure"] = traceback.format_exc()
        print(name, type(exc).__name__, str(exc)[:200], flush=True)
    expected = program().clone()
    for key, run in functions.items():
        program.buffers["output"].fill_(float("nan"))
        observed = run()
        result["methods"][key] = dict(**check(observed, reference, baseline), ns=[],
                                     identical=torch.equal(expected.view(torch.int32), observed.view(torch.int32)))
    order = list(functions)
    randomizer = random.Random(seed)
    for repeat in range(17):
        randomizer.shuffle(order)
        for key in order:
            elapsed, output = timed(functions[key])
            result["methods"][key]["ns"].append(elapsed)
    assert all(bool(guard.isnan().all()) for guard in program.guards)
    print(name, seed, plan.name, {key: (rec["valid"], rec["identical"])
                                 for key, rec in result["methods"].items()}, flush=True)
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    config.freezing = True
    library = backend()
    library.manual.argtypes = [ct.POINTER(Command)] + [ct.c_int] * 4
    library.manual.restype = None
    print(torch.__version__, config.freezing, config.cpp.cxx)
    with torch.inference_mode():
        for seed in (319, 442, 589, 631, 787):
            for name, graph in cases(platform.system()).items():
                with Path("raw", f"{name}-{seed}.json").open("x") as output:
                    json.dump(control(library, graph, name, seed), output, indent=1, allow_nan=False)
