"""Four independent calibration requests, eight disjoint measurement requests."""
import ctypes as ct
import json
import math
from pathlib import Path
import random
from statistics import median
import sys
from time import perf_counter_ns as clock

import torch

from conditioning import calibrated_choice
from range import generate
from screen import Call, Case, MODES, buffers, build, check, elapsed, original, weights


CASES = {
    "repeat": Case(128, 64, 2048, 64, "continuous", 0, .01),
    "fresh": Case(111, 80, 3072, 48, "continuous", 0, 1/64),
    "merge": Case(111, 80, 3072, 48, "continuous", 40, 1/64),
    "offset": Case(111, 80, 3072, 48, "continuous", 0, 1/64),
    "control": Case(111, 80, 3072, 48, "plain"),
    "extreme": Case(111, 80, 3072, 48, "continuous", 40, 1.e-4),
}
MODES.update(chol=2, unfused=5)


def run(lib, name, case, seed, probe_builder=None):
    basis, reader, requests = generate(case, seed, 12)
    if name in ("offset", "shift", "transfer", "rare"):
        for index, (source, _) in enumerate(requests):
            if index >= 4 and name not in ("offset", "rare"):
                break
            affected = case.rows - 3 if index >= 4 and name == "rare" else case.rows
            region = source[:affected, :case.width // 2]
            region += .1 * torch.randn_like(region)
    assert all(not torch.equal(requests[first][0], requests[second][0])
               for first in range(12) for second in range(first))
    out, workspace, guards = buffers(case, requests)
    order = list(MODES)
    generator = random.Random(seed)
    generator.shuffle(order)
    start = clock()
    base = original(basis, reader, requests[:4], False)
    exact = original(basis, reader, requests[:4], True)
    scores, methods, functions = {}, {}, {}
    for key in order:
        prep, params = elapsed(lambda: weights(basis, reader, key))
        binding, calls = elapsed(lambda: build(case, key, requests, params, out, workspace))
        functions[key] = calls
        out.fill_(math.nan)
        lib.run(calls, 4)
        result = check(out[:4], exact, base)
        methods[key] = dict(calibration=result, bind_ns=binding, setup_ns=prep,
                            pairs=len(params[2]), calibration_ns=[], ns=[])
        assert all(bool(guard.isnan().all()) for guard in guards)
    setup_order = order.copy()
    if "unfused" in functions:
        assert torch.equal(functions["paired"].refs[0][0], functions["unfused"].refs[0][0])
    calibration_order = []
    for iteration in range(7):
        generator.shuffle(order)
        calibration_order.append(order.copy())
        for key in order:
            calls = functions[key]
            duration, _ = elapsed(lambda: lib.run(calls, 4))
            methods[key]["calibration_ns"].append(duration)
    for key in order:
        if methods[key]["calibration"]["valid"]:
            scores[key] = median(methods[key]["calibration_ns"][2:])
    calibration_gap = float((base.double() - exact).abs().max())
    candidates = [(key, scores[key], *methods[key]["calibration"]["errors"]) for key in scores]
    policies = {
        "fast": calibrated_choice(candidates, calibration_gap, separate=False),
        "separate": calibrated_choice(candidates, calibration_gap),
        "no_pair": calibrated_choice([row for row in candidates if row[0] not in
                                      ("paired", "paired32", "unfused", "unit")], calibration_gap)
    }
    selected = min(scores, key=scores.get) if scores else None
    decision = clock() - start
    probe_result = None
    if probe_builder is not None:
        probe_start = clock()
        challenge = requests[:2] + [probe_builder(basis, item) for item in requests[2:4]]
        probe_base = original(basis, reader, challenge, False)
        probe_exact = original(basis, reader, challenge, True)
        probe_gap = float((probe_base.double() - probe_exact).abs().max())
        candidates = []
        for key in order:
            calls = build(case, key, challenge, functions[key].refs[0], out, workspace)
            out.fill_(math.nan)
            lib.run(calls, 4)
            test = check(out[:4], probe_exact, probe_base)
            methods[key]["probe"] = test
            candidates.append((key, median(methods[key]["calibration_ns"][2:]), *test["errors"]))
        policies["probe"] = calibrated_choice(candidates, probe_gap)
        policies["probe_direct"] = calibrated_choice(candidates, probe_gap, separate=False)
        policies["probe_no_pair"] = calibrated_choice([row for row in candidates if row[0] != "paired"], probe_gap)
        probe_result = dict(gap=probe_gap, extra_ns=clock()-probe_start)
    base = original(basis, reader, requests[4:], False)
    exact = original(basis, reader, requests[4:], True)
    remaining = {}
    for key in order:
        calls = functions[key]
        current = ct.cast(ct.byref(calls, 4 * ct.sizeof(Call)), ct.POINTER(Call))
        remaining[key] = current
        out.fill_(math.nan)
        lib.run(current, 8)
        assert bool(out[:4].isnan().all())
        first = out[4:].clone()
        out.fill_(math.nan)
        lib.run(current, 8)
        assert torch.equal(out[4:].view(torch.int32), first.view(torch.int32))
        methods[key].update(**check(first, exact, base))
    history = []
    for iteration in range(15):
        generator.shuffle(order)
        history.append(order.copy())
        for key in order:
            current = remaining[key]
            duration, _ = elapsed(lambda: lib.run(current, 8))
            methods[key]["ns"].append(duration)
    for key in order:
        out.fill_(math.nan)
        lib.run(remaining[key], 8)
        assert check(out[4:], exact, base) == {field: methods[key][field] for field in ("valid", "errors")}
        assert bool(out[:4].isnan().all()) and all(bool(guard.isnan().all()) for guard in guards)
    return dict(seed=seed, requests=8, case=vars(case), name=name, decision_ns=decision, policies=policies,
                probe_result=probe_result,
                reference_gap=float((base.double() - exact).abs().max()), calibration_gap=calibration_gap,
                selected=selected, methods=methods, setup_order=setup_order,
                calibration_order=calibration_order, order=history)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    lib = ct.CDLL(str(Path("kernel.so").resolve()))
    lib.run.argtypes = [ct.POINTER(Call), ct.c_int]
    lib.run.restype = None
    assert lib.single_thread()
    seed = int(sys.argv[1])
    for name, case in CASES.items():
        result = run(lib, name, case, seed)
        with Path("raw", f"{name}-{seed}.json").open("x") as output:
            json.dump(result, output, allow_nan=False, indent=1)
        print(name, seed, result["selected"], [key for key, row in result["methods"].items() if row["valid"]], flush=True)
