"""Confirmation on fresh seeds. Use the same proof and timing order for both policies."""
import copy
import hashlib
import json
from pathlib import Path
from random import Random
from time import perf_counter_ns as now

import numpy as np
import torch
from torch import fx
from graph_trial import CASES,Residual,sample,Device,compile_graph,errors

SEEDS = (37007,37013,37021,37039,37049)
POLICIES = ("independent_bounded","bounded")


def pair(spec,seed,n,device,model):
    rng = np.random.Generator(np.random.PCG64(seed))
    gm = fx.symbolic_trace(Residual(spec,rng).eval()).eval()
    validation,x = [sample(rng,spec[:2],23) for _ in range(2)]
    digest = hashlib.sha256()
    for tensor in (*gm.parameters(),validation,x):
        digest.update(tensor.detach().numpy())
    ref,high = gm(x),copy.deepcopy(gm).double()(x.double())
    order = list(POLICIES)
    random = Random(seed+n)
    programs = {}
    compile_ns = {k:[] for k in order}
    # Two balanced pairs of preparations, each re-creating both programs.
    for _ in range(2):
        random.shuffle(order)
        for keys in (order,order[::-1]):
            programs.clear()
            for k in keys:
                programs[k] = compile_graph(gm,validation,device,model,calls=n,policy=k)
                compile_ns[k].append(programs[k].stats["total_ns"])
    def verify():
        return {k:errors(programs[k](x),ref,high) for k in POLICIES}
    pre = verify()
    times = {k:[] for k in order}
    for _ in range(23):
        random.shuffle(order)
        for keys in (order,order[::-1]):
            for k in keys:
                program = programs[k]
                start = now()
                result = program(x)
                times[k].append(now()-start)
                del result
    return dict(spec=spec,seed=seed,calls=n,digest=digest.hexdigest(),pre=pre,post=verify(),
                stats={k:programs[k].stats for k in order},compile_ns=compile_ns,forward=times)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    device = Device("graph/native.so")
    model = json.loads(Path("graph/model.json").read_text())
    with torch.inference_mode(),Path("confirm/data.jsonl").open("x") as out:
        for case in CASES:
            for seed in SEEDS:
                for n in (1,10000):
                    print(json.dumps(pair(case,seed,n,device,model),allow_nan=False,
                                     separators=(",",":")),file=out,flush=True)
            print(case)
