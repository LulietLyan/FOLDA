"""M4 full-forward evaluation. TorchInductor is required, no eager fallback."""
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import sys
from statistics import median
from time import perf_counter_ns as now

import torch
from torch import fx, nn
from torch._dynamo.utils import counters
from torch._inductor import config

from protocol import (SEEDS, MAIN, READOUTS, GQA, WARM, ROUNDS, PILOT_WARM,
                      PILOT_ROUNDS, TOL)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"compiler"))
from folda.demand import compile_demands
from folda.demand_groups import ReadoutSearch
from folda.demand_space import partition


class Readers(nn.Module):
    def __init__(self,kind,k,q):
        super().__init__()
        self.fc = nn.Linear(k,128)
        self.fc.weight.copy_(torch.randint(-4,5,(128,k)).float()/256)
        self.fc.bias.copy_(torch.randint(-8,9,(128,)).float()/32)
        a,b,c,d = torch.randint(-3,4,(4,128)).float()/8
        masks = {"two":(a,b,a+b,a-b,2*a+b,a-2*b),
                 "three":(a,b,c,a+b,a-c,b+c),
                 "mixed":(a,2*a,-a,b), "one":(a,2*a,-a,3*a), "full":(a,b,c,d)}
        self.q = q
        for i,v in enumerate(masks[kind][:q]):
            self.register_buffer(f"v{i}",v)

    def forward(self,x):
        h = self.fc(x)
        return tuple(torch.mean(h*getattr(self,f"v{i}")+(i-2)/16,dim=-1)
                     for i in range(self.q))


class Causal(nn.Module):
    def forward(self,q,k,v):
        n = k.shape[0]
        y = torch.nn.functional.scaled_dot_product_attention(
            q.view(n,4,128).transpose(0,1), k.expand(4,-1,-1),
            v.expand(4,-1,-1), is_causal=True)
        return y.transpose(0,1).contiguous().view(4*n,128)


def compile_graph(module, args, meta):
    torch._dynamo.reset()
    started = now()
    before = counters["stats"]["unique_graphs"]
    compiled = torch.compile(module, backend="inductor", fullgraph=True, dynamic=False)
    compiled(*args)
    meta["inductor_start_ns"] = now()-started
    meta["graphs"] = counters["stats"]["unique_graphs"]-before
    if meta["graphs"] < 1:
        raise RuntimeError("no captured graph")
    return lambda: compiled(*args)


def tag(ids,mode):
    return mode[0]+"".join(map(str,ids))


def select(search, pilot, rng, meta):
    # Identical prices and implementation choices for uncompressed groups.
    z = pilot.double()
    out = [None]*search.count
    groups = {}
    for mask in range(1,1<<search.count):
        ids = tuple(i for i in search.full if mask & (1<<i))
        tail = tuple(((i,),"direct") for i in search.full if i not in ids)
        for mode in search.options(ids):
            groups[ids,mode] = search.build(((ids,mode),)+tail)
    samples = {key:[] for key in groups}
    keys = list(groups)
    for _ in range(PILOT_WARM+PILOT_ROUNDS):
        rng.shuffle(keys)
        for key in keys:
            method = groups[key].read
            started = now()
            method(z,0,out)
            samples[key].append(now()-started)
    cost = {k:median(v[PILOT_WARM:]) for k,v in samples.items()}
    meta["pilot_ns"] = {tag(*k):v for k,v in samples.items()}
    meta["plans"] = {}
    programs = {}
    for label in ("independent","folda"):
        start = now()
        if label=="independent":
            _,plan = partition(search.count,lambda ids: (
                (cost[ids,mode],mode) for mode in ("direct","vectors") if (ids,mode) in cost))
        else:
            _,plan = search.choose(lambda ids,mode:cost[ids,mode])
        meta[label+"_solve_ns"] = now()-start
        meta["plans"][label] = [tag(*p) for p in plan]
        programs[label] = search.build(plan)
    return programs


def digest(*tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.contiguous().numpy().tobytes())
    return h.hexdigest()


def readouts(name, seed, meta):
    kind,m,k,q,rank = READOUTS[name]
    torch.manual_seed(seed)
    gm = fx.symbolic_trace(Readers(kind,k,q).eval())
    pilot,x = torch.randn(2,m,k)
    meta["input"] = digest(pilot,x,gm.fc.weight,gm.fc.bias)
    meta["masks"] = [digest(getattr(gm,f"v{i}")) for i in range(q)]
    refs = gm(x),copy.deepcopy(gm).double()(x.double())
    start = now()
    graph = compile_demands(gm)
    meta["prepare_ns"] = now()-start
    start = now()
    search = ReadoutSearch(graph.folda_statistics,vector_plans=True)
    meta["rank"] = search.space.width
    assert meta["rank"]==rank
    meta["factor_ns"] = now()-start
    start = now()
    programs = select(search,pilot,random.Random(seed+q),meta)
    meta["calibration_ns"] = now()-start
    def bind(module):
        g = copy.deepcopy(graph)
        g.folda_statistics = module
        return lambda: g(x)
    methods = {k:bind(mod) for k,mod in programs.items()}
    if name in MAIN:
        methods.update(torch=lambda:gm(x),inductor=compile_graph(gm,(x,),meta))
    if meta["plans"]["independent"]==meta["plans"]["folda"]:
        del methods["folda"]
        meta["same"] = True
    return methods,refs


def attention(name, meta):
    sys.path.insert(0,str(ROOT/"benchmarks/gqa"))
    from bench import Native, visible
    n = GQA[name]
    q,k,v,y = [torch.from_file(f"inputs/{n}-0-{key}.bin",
                               size=n*128*(4 if key in "qy" else 1)).view(-1,128)
               for key in "qkvy"]
    meta["input"] = digest(q,k,v,y)
    mask = torch.arange(n)[None,:] > torch.arange(n*4)[:,None]//4
    refs = []
    for dtype in (torch.float32,torch.float64):
        score = q.to(dtype) @ k.to(dtype).T / math.sqrt(128)
        refs.append(score.masked_fill(mask,-math.inf).softmax(1) @ v.to(dtype))
    refs.append(y)
    compiled = compile_graph(Causal().eval(),(q,k,v),meta)
    op = Native(q,k,v,visible(n,4,n),True,256,True,3,"flow",65536)
    meta["native"] = op.meta
    def execute():
        # Hand the caller a fresh output, including the copy in timing.
        return op().clone()
    def guard():
        assert op.buf[-32:].isnan().all() and op.out[-1].isnan().all()
        op.out.fill_(float("nan"))
    return dict(inductor=compiled,folda=execute),refs,guard


def check(value, refs):
    def outputs(x):
        return x if isinstance(x,tuple) else (x,)
    vals = outputs(value)
    errors = []
    for ref in refs:
        assert len(vals)==len(outputs(ref))
        for a,b in zip(vals,outputs(ref)):
            assert a.shape==b.shape and a.dtype==torch.float32 and a.is_contiguous()
            assert torch.isfinite(a).all() and torch.isfinite(b).all()
        errors.append(max((a.double()-b.double()).abs().max().item()
                          for a,b in zip(vals,outputs(ref))))
    if not all(math.isfinite(x) and x<TOL for x in errors):
        raise ArithmeticError(errors)
    return errors


def run(name, seed):
    r = dict(name=name,seed=seed,same=False,rounds=[])
    if name in GQA:
        methods,refs,guard = attention(name,r)
    else:
        methods,refs = readouts(name,seed,r)
        guard = lambda: None
    guard()
    r["pre"] = {n:check(f(),refs) for n,f in methods.items()}
    order = list(methods)
    rng = random.Random(seed)
    captured = counters["stats"]["unique_graphs"]
    for _ in range(WARM+ROUNDS):
        rng.shuffle(order)
        record = {}
        for key in order:
            f = methods[key]
            start = now()
            output = f()
            record[key] = now()-start
            del output
        r["rounds"].append(record)
    assert captured==counters["stats"]["unique_graphs"]
    guard()
    r["post"] = {n:check(f(),refs) for n,f in methods.items()}
    guard()
    print(name,seed,r.get("plans"),{k:median(x[k] for x in r["rounds"][WARM:]) for k in methods},flush=True)
    return r


if __name__=="__main__":
    assert __debug__
    suite,seed = sys.argv[1],int(sys.argv[2])
    assert suite in ("readouts","gqa") and seed in SEEDS
    if suite=="readouts":
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    else:
        sys.path.insert(0,str(ROOT/"benchmarks/gqa"))
        import bench
    config.freezing = True
    print(torch.__version__,torch.get_num_threads(),config.freezing,flush=True)
    names = list(READOUTS if suite=="readouts" else GQA)
    random.Random(seed).shuffle(names)
    with torch.inference_mode():
        for name in names:
            data = run(name,seed)
            with Path(f"raw/{name}-{seed}.json").open("x") as f:
                json.dump(data,f,allow_nan=False)
