"""Fan out the single readout of #18 and #51. Never count these as original tasks."""
import copy
import json
import operator
from pathlib import Path
import random
import sys
from time import perf_counter_ns as now

import torch
from torch._inductor import config
from torch._dynamo.utils import counters
from demands import ROOT, catalog, load, trace, compile_demands, ReadoutSearch

sys.path.insert(0, str(ROOT/"experiments/paper"))
from measure import digest, select, compile_graph, check, WARM, ROUNDS


def fanout(gm):
    end = next(n for n in gm.graph.nodes if n.target in (torch.sum, torch.mean))
    # Copy the downstream slice, including the residual on task 51.
    nodes = list(gm.graph.nodes)
    output = nodes[-1]
    root = end.args[0]
    b = (torch.arange(8192) % 3 - 1).float()
    outputs = [output.args[0]]
    with gm.graph.inserting_before(output):
        for i, mask in enumerate((b, 1+b, 1-b)):
            name = f"mask{i}"
            gm.register_buffer(name, mask)
            weighted = gm.graph.call_function(operator.mul, (root, gm.graph.get_attr(name)))
            mapping = {root: weighted}
            for node in nodes[nodes.index(end):-1]:
                mapping[node] = gm.graph.node_copy(node, lambda x: mapping.get(x, x))
            outputs.append(mapping[output.args[0]])
        gm.graph.output(tuple(outputs))
    gm.graph.erase_node(output)
    gm.graph.lint()
    gm.recompile()
    return gm


def run(row, seed):
    model, (x,) = load(row, seed, Path("level2"))
    base = trace(model)
    original = base(x)
    gm = fanout(base)
    refs = gm(x), copy.deepcopy(gm).double()(x.double())
    assert torch.equal(original, refs[0][0])
    data = dict(id=row["id"], seed=seed, shape=list(x.shape), source=row["sha256"],
                inputs=digest(x, *gm.state_dict().values()), rounds=[])
    graph = compile_demands(gm)
    search = ReadoutSearch(graph.folda_statistics, vector_plans=True)
    # The intended masks have rank two. Rounding in AW can increase stored rank.
    assert search.count == 4 and 2 <= search.space.width <= 4
    p = graph.folda_statistics.packed[:, :-1]
    data["relation_residual"] = [float((p[0]+s*p[1]-p[j]).abs().max())
                                 for s, j in ((1, 2), (-1, 3))]
    data.update(rank=search.space.width, selected=search.space.selected)
    programs = select(search, torch.rand_like(x), random.Random(seed+4), data)
    methods = {"torch": lambda: gm(x), "inductor": compile_graph(gm, (x,), data)}
    for label, module in programs.items():
        g = copy.deepcopy(graph)
        g.folda_statistics = module
        methods[label] = lambda g=g: g(x)
    if data["plans"]["independent"] == data["plans"]["folda"]:
        del methods["folda"]
    def errors(fn):
        try:
            return check(fn(), refs)
        except ArithmeticError as e:
            return e.args[0]
    data["pre"] = {key: errors(fn) for key, fn in methods.items()}
    order = list(methods)
    captured = counters["stats"]["unique_graphs"]
    rng = random.Random(seed)
    for _ in range(WARM+ROUNDS):
        rng.shuffle(order)
        times = {}
        for key in order:
            fn = methods[key]
            start = now()
            result = fn()
            times[key] = now()-start
            del result
        data["rounds"].append(times)
    assert captured == counters["stats"]["unique_graphs"]
    data["post"] = {key: errors(fn) for key, fn in methods.items()}
    print(seed, row["id"], data["plans"], data["post"], flush=True)
    with Path(f"derived/{row['id']}-{seed}.json").open("x") as stream:
        json.dump(data, stream, allow_nan=False)


if __name__ == "__main__":
    assert __debug__
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    config.freezing = True
    seed = int(sys.argv[1])
    rows = [r for r in catalog() if r["id"] in (18, 51)]
    random.Random(seed).shuffle(rows)
    with torch.inference_mode():
        for row in rows:
            run(row, seed)
