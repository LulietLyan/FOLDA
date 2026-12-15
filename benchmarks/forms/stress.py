import ctypes as ct
import json
from pathlib import Path
import platform
import random
import sys

import torch

from bench import Command, FIXED, Graph, Program, backend, cases, check, choose, enumerate_plans, inputs, original, timed
from coordinates import trial


def paired(library, graph, seed):
    data = inputs(graph, seed)
    reference = original(graph, {key: value.double() for key, value in data.items()})
    baseline = original(graph, data)
    plan = choose(enumerate_plans(graph, reassociate=True, immutable=FIXED, tiles=(64,)), 1024)
    program = Program(library, graph, plan, data)
    program.prepare()
    mode = dict(fold_none=0, fold_left_joined=1 if graph.rms else 2, keep_left=3,
                keep_direct=4, fold_right=5)[plan.name]
    expected = program().clone()
    repeats = 16
    records = {"automatic": [], "manual": []}
    initial = ["automatic"] * 6 + ["manual"] * 6
    random.Random(seed).shuffle(initial)
    for first in initial:
        second = "automatic" if first == "manual" else "manual"
        for label in (first, second):
            args = (*program.args, graph.outputs, mode if label == "manual" else -1)
            program.buffers["output"].fill_(float("nan"))
            library.batch(*args, 3)
            elapsed, _ = timed(lambda: library.batch(*args, repeats))
            records[label].append(elapsed)
            assert torch.equal(expected.view(torch.int32), program.buffers["output"].view(torch.int32))
    assert all(bool(guard.isnan().all()) for guard in program.guards)
    return dict(order=initial, repeats=repeats, ns=records, **check(expected, reference, baseline))


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    library = backend()
    library.batch.argtypes = [ct.POINTER(Command)] + [ct.c_int] * 7
    library.batch.restype = None
    seed = int(sys.argv[1])
    for name, graph in cases(platform.system()).items():
        with Path("raw", f"{name}-{seed}.json").open("x") as output:
            json.dump(paired(library, graph, seed), output, indent=1, allow_nan=False)
    if seed == 887:
        with Path("stress.jsonl").open("x") as output:
            for challenge in range(2000, 2128):
                result = trial(library, "cancel", Graph(32, 2, 512, 8, rms=True), challenge)
                print(json.dumps(result, allow_nan=False), file=output)
