"""Two separate deployments. Each pays for only its own search space."""
import copy
import json
from pathlib import Path
import random
import sys
from statistics import median
from time import perf_counter_ns as now

import torch
from torch import fx
from measure import Readers, check, compile_demands, digest, ReadoutSearch, tag
from protocol import MAIN, SEEDS, WARM, ROUNDS, PILOT_WARM, PILOT_ROUNDS


def deploy(model, pilot, seed, share):
    rng = random.Random(seed)
    stages = {}
    begin = now()
    gm = fx.symbolic_trace(model)
    stages["trace"] = now()-begin
    graph = compile_demands(gm, timings=stages)
    t = now()
    q = len(graph.folda_statistics.keep)
    ids = [tuple(i for i in range(q) if mask & (1<<i)) for mask in range(1, 1<<q)]
    stages["index"] = now()-t
    t = now()
    search = ReadoutSearch(graph.folda_statistics, vector_plans=True, share=share)
    if share:
        for subset in ids:
            search.subspace(subset)
    stages["factor" if share else "init"] = now()-t
    t = now()
    groups = {}
    for subset in ids:
        tail = tuple(((i,), "direct") for i in search.full if i not in subset)
        for mode in search.options(subset):
            groups[subset, mode] = search.build(((subset, mode),)+tail)
    stages["generate"] = now()-t
    t = now()
    z = pilot.double()
    out = [None]*search.count
    samples = {key: [] for key in groups}
    keys = list(groups)
    for _ in range(PILOT_WARM+PILOT_ROUNDS):
        rng.shuffle(keys)
        for key in keys:
            read = groups[key].read
            start = now()
            read(z, 0, out)
            samples[key].append(now()-start)
    costs = {k: median(v[PILOT_WARM:]) for k,v in samples.items()}
    stages["calibrate"] = now()-t
    t = now()
    _, plan = search.choose(lambda subset, mode: costs[subset, mode])
    stages["solve"] = now()-t
    t = now()
    graph.folda_statistics = search.build(plan)
    stages["install"] = now()-t
    total = now()-begin
    mod = graph.folda_statistics
    return graph, dict(total=total, stages=stages, plan=[tag(*p) for p in plan],
                       parameters=sum(v.numel()*v.element_size() for v in mod.buffers()),
                       rank=search.space.width if share else None,
                       pilot={tag(*k): v for k,v in samples.items()})


def projection_pair(model, dependent):
    # The same four independent masks in both runs. The added directions
    # vanish only in the linear part of the constrained projection.
    model.v2[-4:] += torch.tensor([1., 1., -1., 0.])
    model.v3[-4:] += torch.tensor([1., -1., 0., -1.])
    if dependent:
        w = model.fc.weight
        w[-2] = w[-4]+w[-3]
        w[-1] = w[-4]-w[-3]


def experiment(name, seed, pair=False):
    kind, m, k, q, r = MAIN["wide" if pair else name]
    torch.manual_seed(seed)
    model = Readers(kind,k,q).eval()
    if pair:
        projection_pair(model, name=="constrained")
        r = 2 if name=="constrained" else 4
    pilot, x = torch.randint(-128,129,(2,m,k)).float()/64
    # Hash the bytes in the same order on both machines, including all masks.
    tensors = [pilot, x, *[v for _,v in sorted(model.state_dict().items())]]
    data = dict(name=name, seed=seed, sha256=digest(*tensors), rounds=[])
    if pair:
        cert = compile_demands(fx.symbolic_trace(model),certify_masks=True).folda_statistics
        data["mask_rank"] = ReadoutSearch(cert,proof="masks").space.width
        assert data["mask_rank"]==4
        data["common"] = digest(pilot,x,model.fc.weight[:-2],model.fc.bias,
                                *(getattr(model,f"v{i}") for i in range(q)))
    refs = model(x), copy.deepcopy(model).double()(x.double())
    methods = {}
    order = ["independent","folda"]
    rng = random.Random(seed+q)
    rng.shuffle(order)
    data["order"] = order.copy()
    for key in order:
        methods[key], data[key] = deploy(model, pilot, seed+q, key=="folda")
    assert data["folda"]["rank"] == r
    if data["folda"]["plan"] == data["independent"]["plan"]:
        del methods["folda"]
        order.remove("folda")
    data["pre"] = {key: check(fn(x),refs) for key,fn in methods.items()}
    for _ in range(WARM+ROUNDS):
        rng.shuffle(order)
        times = {}
        for key in order:
            fn = methods[key]
            start = now()
            result = fn(x)
            times[key] = now()-start
            del result
        data["rounds"].append(times)
    data["post"] = {key: check(fn(x),refs) for key,fn in methods.items()}
    print(seed, name, data["independent"]["plan"], data["folda"]["plan"],flush=True)
    return data


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable checks")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(torch.__version__, torch.get_num_threads())
    seed = int(sys.argv[1])
    assert seed in SEEDS
    with torch.inference_mode():
        pair = sys.argv[2:]==["projection"]
        names = ["original","constrained"] if pair else list(MAIN)
        folder = Path("projection" if pair else "standalone")
        random.Random(seed).shuffle(names)
        for name in names:
            record = experiment(name, seed, pair)
            with (folder/f"{name}-{seed}.json").open("x") as f:
                json.dump(record, f, allow_nan=False)
