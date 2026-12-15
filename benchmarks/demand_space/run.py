"""Synthetic FX multi-reader diagnostic. No new native backends."""
from pathlib import Path
import copy
import json
import os
import random
from statistics import median
import sys
from time import perf_counter_ns as now

import torch
from torch import nn, fx

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"compiler"))
from folda.demand import compile_demands
from folda.demand_groups import ReadoutSearch

CASES = [("one",32,128),("one",128,4096),("two",128,4096),
         ("mixed",128,4096),("full",128,4096),("mixed",512,512)]
VECTOR_CASES = [("two",128,4096),("two",32,1024),("two",256,2048),("full",128,4096)]
WARM = 3


class Readouts(nn.Module):
    def __init__(self,k,kind):
        super().__init__()
        self.fc = nn.Linear(k,128)
        self.fc.weight.copy_(torch.randint(-4,5,(128,k)).float()/256)
        self.fc.bias.copy_(torch.randint(-8,9,(128,)).float()/32)
        a,b,c,d = torch.randint(-3,4,(4,128)).float()/8
        masks = {"one":(a,2*a,-a,3*a),"two":(a,b,a+b,a-b),
                 "full":(a,b,c,d),"mixed":(a,2*a,-a,b)}[kind]
        for i,t in enumerate(masks):
            self.register_buffer("v"+str(i),t)

    def forward(self,x):
        y = self.fc(x)
        return (torch.mean(y*self.v0,dim=1),torch.mean(y*self.v1+0.5,dim=-1,keepdim=True),
                torch.mean(y*self.v2,dim=1),torch.mean(y*self.v3-0.125,dim=-1))


def tag(plan):
    return "+".join(kind[0]+"".join(str(i) for i in ids) for ids,kind in plan)


def check(values, refs):
    worst = []
    for ref in refs:
        assert len(values)==len(ref)
        for a,b in zip(values,ref):
            assert a.shape==b.shape and a.dtype==torch.float32 and a.is_contiguous()
            assert a.isfinite().all()
        worst.append(max((a.double()-b.double()).abs().max().item() for a,b in zip(values,ref)))
    assert max(worst)<1e-4, worst
    return worst


def sample(gm, seed, case, vector_plans):
    if vector_plans and os.getenv("FOLDA_FIXTURES"):
        from fixtures import load_inputs
        return load_inputs(Path(os.environ["FOLDA_FIXTURES"]),gm,seed,case)
    _,m,k = case
    return torch.randn(2,m,k)


def bench(case,seed,vector_plans=False):
    kind,m,k=case
    torch.manual_seed(seed)
    rng = random.Random(seed)
    gm = fx.symbolic_trace(Readouts(k,kind).eval())
    pilot, x = sample(gm,seed,case,vector_plans)
    truth = gm(x), copy.deepcopy(gm).double()(x.double())
    t = now()
    graph = compile_demands(gm)
    original = graph.folda_statistics
    prep = now()-t
    t = now()
    search = ReadoutSearch(original, vector_plans=vector_plans)
    setup = now()-t
    assert search.space.width=={"one":1,"two":2,"mixed":2,"full":4}[kind]
    t = now()
    mac_cost, mac_plan = search.choose(search.macs)
    mac_ns = now()-t
    # Timed group costs use a different input and exclude common input conversion.
    t = now()
    z = pilot.double()
    out = [None]*search.count
    groups = {}
    for mask in range(1,1<<search.count):
        ids = tuple(i for i in search.full if mask & (1<<i))
        for mode in search.options(ids):
            groups[ids,mode] = search.build(((ids,mode),)+tuple(
                ((i,),"direct") for i in search.full if i not in ids))
    samples = {key:[] for key in groups}
    keys = list(samples)
    for _ in range(10):
        rng.shuffle(keys)
        for key in keys:
            fn = groups[key].read
            start = now()
            fn(z,0,out)
            samples[key].append(now()-start)
    cost = {key:median(v[WARM:]) for key,v in samples.items()}
    _, timed_plan = search.choose(lambda ids,mode:cost[ids,mode])
    calibration = now()-t
    def price(plan):
        return sum(search.macs(ids,mode) for ids,mode in plan)
    candidates = list(search.schedules())
    assert mac_cost == min(map(price,candidates))
    assert sum(cost[p] for p in timed_plan)==min(sum(cost[p] for p in plan) for plan in candidates)
    programs = {tag(p):search.build(p) for p in candidates}
    assert len(programs)==len(candidates)
    programs.update(legacy=original,torch=None)
    def bind(name):
        if name=="torch":
            return gm
        graph.folda_statistics = programs[name]
        return graph
    names = list(programs)
    errors = {name:check(bind(name)(x),truth) for name in names}
    rounds = []
    for _ in range(WARM+15):
        rng.shuffle(names)
        timing = {}
        for name in names:
            fn = bind(name)
            start = now()
            fn(x)
            timing[name] = now()-start
        rounds.append(timing)
    post = {name:check(bind(name)(x),truth) for name in names}
    return dict(case=case,rank=search.space.width,seed=seed,setup_ns=setup,prepare_ns=prep,
                search_ns=mac_ns,calibrate_ns=calibration,mac=tag(mac_plan),auto=tag(timed_plan),
                direct="d0123",basis="b0123" if search.space.width<4 else "d0123",
                warmup=WARM,rounds=rounds,errors=errors,post=post,
                candidates={tag(p):price(p) for p in candidates},
                calibration={tag((k,)):v for k,v in samples.items()})


if __name__=="__main__":
    assert __debug__
    torch.set_num_threads(1)
    seed = int(sys.argv[1])
    vectors = sys.argv[2:]==["vectors"]
    cases = (VECTOR_CASES if vectors else CASES).copy()
    random.Random(seed).shuffle(cases)
    print(torch.__version__,torch.get_num_threads(),torch.__config__.show(),flush=True)
    with torch.inference_mode():
        for case in cases:
            result=bench(case,seed,vectors)
            path=Path("raw")/("-".join(map(str,(*case,seed)))+".json")
            with path.open("x") as f:
                json.dump(result,f)
            print(case,result["auto"],result["mac"],flush=True)
