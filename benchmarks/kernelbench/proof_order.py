"""Same derived graphs. Force every one-group mode with mask-space evidence."""
import copy
import json
from pathlib import Path
import random
import sys
from time import perf_counter_ns as now

import torch
from derived import (catalog, load, trace, fanout, digest, compile_demands, ReadoutSearch,
                     check, WARM, ROUNDS)


def run(row, seed):
    model, (x,) = load(row, seed, Path("level2"))
    gm = fanout(trace(model))
    refs = gm(x), copy.deepcopy(gm).double()(x.double())
    graph = compile_demands(gm, certify_masks=True)
    mod = graph.folda_statistics
    mask = ReadoutSearch(mod, vector_plans=True, proof="masks")
    product = ReadoutSearch(mod)
    assert mask.space.width==2
    record = dict(id=row["id"], seed=seed, inputs=digest(x,*gm.state_dict().values()),
                  masks=mask.space.width, product=product.space.width,
                  decoder=[[str(x) for x in r] for r in mask.space.decoder], rounds=[])
    programs = {}
    for name in mask.options(mask.full):
        g = copy.deepcopy(graph)
        g.folda_statistics = mask.build(((mask.full,name),))
        programs[name] = g
    def check_all():
        errors = {}
        for key, fn in programs.items():
            try:
                errors[key] = check(fn(x),refs)
            except ArithmeticError as e:
                errors[key] = e.args[0]
        return errors
    record["pre"] = check_all()
    rng = random.Random(seed)
    order = list(programs)
    for _ in range(WARM+ROUNDS):
        rng.shuffle(order)
        times = {}
        for key in order:
            fn = programs[key]
            start = now()
            y = fn(x)
            times[key] = now()-start
            del y
        record["rounds"].append(times)
    record["post"] = check_all()
    with Path(f"proof/{row['id']}-{seed}.json").open("x") as f:
        json.dump(record, f, allow_nan=False)
    print(seed, row["id"], record["post"],flush=True)


if __name__=="__main__":
    assert __debug__
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    seed = int(sys.argv[1])
    rows = [r for r in catalog() if r["id"] in (18,51)]
    random.Random(seed).shuffle(rows)
    with torch.inference_mode():
        for row in rows:
            run(row,seed)
