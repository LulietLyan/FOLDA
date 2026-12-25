"""Calibrate on one frozen graph and transfer the choice to five unseen weights."""
import copy
from pathlib import Path
import json
import random
import sys
from time import perf_counter_ns as now

import torch
from torch import fx
from measure import Readers, check, compile_demands, ReadoutSearch, digest
from folda.readout_tuning import ReadoutTuner
from transfer_cases import PROBE, TARGETS, SHAPES


def execute(tuner,case,seed):
    kind,m,k = case
    torch.manual_seed(seed)
    gm = fx.symbolic_trace(Readers(kind,k,4).eval())
    x = torch.randint(-128,129,(m,k)).float()/64
    stamp = digest(x,*[v for _,v in sorted(gm.state_dict().items())])
    refs = gm(x),copy.deepcopy(gm).double()(x.double())
    t = now()
    graph = compile_demands(gm)
    search = ReadoutSearch(graph.folda_statistics,vector_plans=True)
    prep = now()-t
    assert search.space.width=={"full":4,"two":2}[kind]
    t = now()
    mode,samples = tuner.select(search,x)
    tune = now()-t
    assert bool(samples)==(seed==PROBE)
    def bind(option):
        model = copy.deepcopy(graph)
        model.folda_statistics = search.build(((search.full,option),))
        return lambda: model(x)
    methods = {key:bind(key) for key in search.options(search.full)}
    pre = {key:check(f(),refs) for key,f in methods.items()}
    rounds = []
    if seed!=PROBE:
        order = list(methods)
        rng = random.Random(seed)
        for _ in range(30):
            rng.shuffle(order)
            times = {}
            for key in order:
                fn = methods[key]
                t = now()
                y = fn()
                times[key] = now()-t
                del y
            rounds.append(times)
    post = {key:check(f(),refs) for key,f in methods.items()}
    print(*case,seed,mode,tune,flush=True)
    return dict(case=case,seed=seed,sha256=stamp,prepare_ns=prep,tune_ns=tune,
                mode=mode,calibration=samples,pre=pre,post=post,rounds=rounds)


if __name__=="__main__":
    assert __debug__
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(torch.__version__,torch.get_num_threads())
    tuner = ReadoutTuner()
    with torch.inference_mode():
        for seed in (PROBE,*TARGETS):
            cases = list(SHAPES)
            random.Random(seed).shuffle(cases)
            for case in cases:
                record = execute(tuner,case,seed)
                with Path("transfer", "-".join(map(str,(*case,seed)))+".json").open("x") as f:
                    json.dump(record,f,allow_nan=False)
