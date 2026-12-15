"""Test a single orthogonal coordinate space for all observations of each row."""
from dataclasses import replace
import json
from pathlib import Path
import platform
import random
import sys

import torch

from bench import Graph, FIXED, Program, backend, cases, check, enumerate_plans, inputs, original, timed


def coordinates(graph, data):
    if graph.rectify:
        raise ValueError("a coordinatewise nonlinear reader needs the original basis")
    bases = [data["basis"]]
    if graph.partner:
        bases.append(data["second"])
    orthogonal, triangular = torch.linalg.qr(torch.cat(bases).double().T, mode="reduced")
    encoded = dict(data)
    encoded["basis"] = triangular.T[:graph.source].contiguous()
    if graph.partner:
        encoded["second"] = triangular.T[graph.source:].contiguous()
    encoded["reader"] = (orthogonal.T @ data["reader"].double()).contiguous()
    return replace(graph, hidden=orthogonal.size(1)), encoded


def trial(library, name, graph, seed):
    data = inputs(graph, seed)
    if name == "cancel":
        data["source"][:, 0], data["source"][:, 1] = 1., -1.
        data["basis"][1] = data["basis"][0] + 1.e-4 * data["basis"][1]
    baseline = original(graph, data)
    reference = original(graph, {key: value.double() for key, value in data.items()})
    plans = {plan.name: plan for plan in enumerate_plans(graph, reassociate=True, immutable=FIXED)}
    methods, records = {}, {}
    for label, key in (("direct", "keep_direct"), ("contract", "fold_left_joined"), ("qr", "keep_direct")):
        layout, buffers, plan = graph, data, plans[key]
        preparation = 0
        if label == "qr":
            setup, (layout, exact) = timed(lambda: coordinates(graph, data))
            cast, buffers = timed(lambda: {key: value.float() for key, value in exact.items()})
            preparation = setup + cast
            plan = next(item for item in enumerate_plans(layout, reassociate=True) if item.name == key)
        binding, program = timed(lambda: Program(library, layout, plan, buffers))
        program.args = (*program.args[:-1], graph.hidden)
        methods[label] = program
        if plan.prepare:
            preparation, _ = timed(program.prepare)
        records[label] = dict(**check(program(), reference, baseline), setup_ns=preparation,
                              bind_ns=binding, width=layout.hidden, ns=[])
    if name == "cancel":
        hidden = (exact["source"].double() @ exact["basis"]).float()
        scalar = torch.rsqrt((hidden * hidden).sum(dim=1, keepdim=True) / graph.hidden + 1.e-6)
        records["first_product_double"] = check((hidden @ buffers["reader"]) * scalar, reference, baseline)
    randomizer = random.Random(seed)
    order = list(methods)
    for repeat in range(13):
        randomizer.shuffle(order)
        for label in order:
            elapsed, _ = timed(methods[label])
            records[label]["ns"].append(elapsed)
    for label, method in methods.items():
        records[label]["post"] = check(method(), reference, baseline)
        assert all(bool(guard.isnan().all()) for guard in method.guards)
    print(name, seed, {key: record["valid"] for key, record in records.items()}, flush=True)
    return dict(name=name, seed=seed, methods=records)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    library = backend()
    seed = int(sys.argv[1])
    graphs = cases(platform.system())
    graphs["cancel"] = Graph(32, 2, 512, 8, rms=True)
    for name in ("cancel", "norm", "cross", "narrow"):
        with Path("raw", f"{name}-{seed}.json").open("x") as output:
            json.dump(trial(library, name, graphs[name], seed), output, indent=1, allow_nan=False)
