import ctypes as ct
import json
from pathlib import Path
import platform
import random
import sys

import torch

from bench import (Command, Graph, FIXED, Program, backend, check, enumerate_plans, inputs,
                   original, pmu, timed)


def cancellation(library, seed):
    graph = Graph(32, 2, 512, 8, rms=True)
    data = inputs(graph, seed)
    data["source"][:, 0] = 1.
    data["source"][:, 1] = -1.
    data["basis"][1] = data["basis"][0] + 1.e-4 * data["basis"][1]
    baseline = original(graph, data)
    reference = original(graph, {key: value.double() for key, value in data.items()})
    result = dict(original=check(baseline, reference, baseline))
    for plan in enumerate_plans(graph, reassociate=True, immutable=FIXED):
        program = Program(library, graph, plan, data)
        program.prepare()
        result[plan.name] = check(program(), reference, baseline)
    return result


def bind(program, workspace, slots):
    template, count, rows, block, hidden = program.args
    assert count == 4 and rows == block * len(slots)
    sequence = (Command * (count * len(slots)))()
    for index, slot in enumerate(slots):
        moves = [Command.from_buffer_copy(command) for command in template]
        producer, reduction, reader, scale = moves
        producer.left += index * block * producer.lstride * 4
        scale.result += index * block * scale.stride * 4
        producer.result = reduction.left = reduction.right = reader.left = workspace[slot].data_ptr()
        for offset, command in enumerate(moves):
            sequence[index * count + offset] = command
    return sequence, len(sequence), block, block, hidden


def order_probe(library, seed, block, source, hidden, shared_table=False):
    graph = Graph(12 * block, source, hidden, 32, rms=True)
    data = inputs(graph, seed)
    reference = original(graph, {key: value.double() for key, value in data.items()})
    baseline = original(graph, data)
    plan = next(plan for plan in enumerate_plans(graph, reassociate=True, tiles=(block,))
                if plan.name == "keep_direct_tile" + str(block))
    program = Program(library, graph, plan, data)
    scratch = torch.full((3, block * hidden + 32), float("nan"))
    schedules = dict(ring=[0, 1, 2] * 4, burst=[0] * 4 + [1] * 4 + [2] * 4)
    if shared_table:
        permutation = random.Random(seed).sample(range(3), 3)
        schedules["single"] = [0] * 12
        schedules = {key: [permutation[slot] for slot in slots] for key, slots in schedules.items()}
    events = pmu() if platform.system() == "Linux" else {}
    record = dict(seed=seed, block=block, source=source, hidden=hidden, events=events,
                  schedules=schedules, methods={}, order=[])
    programs = {key: bind(program, scratch, slots) for key, slots in schedules.items()}
    commands = type(programs["ring"][0])()

    def select(key):
        sequence, *rest = programs[key]
        if shared_table:
            ct.memmove(commands, sequence, ct.sizeof(commands))
            return (commands, *rest)
        return programs[key]

    snapshots = []
    for key in programs:
        args = select(key)
        program.buffers["output"].fill_(float("nan"))
        library.execute(*args)
        snapshots.append(program.buffers["output"].clone())
        record["methods"][key] = dict(**check(snapshots[-1], reference, baseline), ns=[], samples=[])
    record["bitwise"] = all(torch.equal(snapshots[0].view(torch.int32), output.view(torch.int32))
                            for output in snapshots[1:])
    assert record["bitwise"] and all(test["valid"] for test in record["methods"].values())
    order = list(programs)
    randomizer = random.Random(seed)
    for repeat in range(24):
        randomizer.shuffle(order)
        record["order"].append(order.copy())
        for key in order:
            args = select(key)
            elapsed, _ = timed(lambda: library.execute(*args))
            record["methods"][key]["ns"].append(elapsed)
    if events:
        for repeat in range(3):
            randomizer.shuffle(order)
            for key in order:
                program.args = select(key)
                record["methods"][key]["samples"].append(program.sample(events))
    assert all(bool(guard.isnan().all()) for guard in program.guards)
    assert bool(scratch[:, -32:].isnan().all())
    return record


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    seed = int(sys.argv[1])
    library = backend()
    shared = "--shared" in sys.argv[2:]
    if shared:
        shapes = [(32, 32, 1024), (32, 48, 1536), (32, 64, 2048)]
    else:
        with Path("raw", f"cancel-{seed}.json").open("x") as output:
            json.dump(cancellation(library, seed), output, indent=1, allow_nan=False)
        shapes = [(32, 32, 1024), (32, 64, 2048), (128, 64, 4096)]
    for block, source, hidden in shapes:
        with Path("raw", f"order-{block}-{hidden}-{seed}.json").open("x") as output:
            json.dump(order_probe(library, seed, block, source, hidden, shared), output, indent=1, allow_nan=False)
        print(seed, block, source, hidden, flush=True)
