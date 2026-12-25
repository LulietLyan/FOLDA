"""Apple M4 full-forward experiment. Run from a fresh root, one process per seed."""
import copy
import json
from pathlib import Path
import random
from statistics import median
import sys
from time import perf_counter_ns as now

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"experiments/paper"))
sys.path.insert(0,str(ROOT/"experiments/kernelbench"))
from measure import Readers, compile_demands, digest, select, check, ReadoutSearch
from protocol import MAIN, SEEDS, WARM, ROUNDS
from standalone import projection_pair
from folda.readout_tiles import Kernels, candidates, price
from derived import catalog, fanout, load, trace

# The three independent workloads use 2, 16 and 64 rank-two input panels.
RUNS = dict(half=2048, stripe=256, fine=64)
EXTRA = ("constrained","unconstrained",*RUNS,"mixedpanels")


def structured(model, span, mixed=False):
    """Four independent disjoint means. Constrain only the producer's rows."""
    for i in range(4):
        getattr(model,f"v{i}").zero_()[32*i:32*i+32] = 1.
    w = model.fc.weight
    for h in range(0,w.size(1),span):
        if mixed and h>=w.size(1)//2:
            break
        s = slice(h,h+span)
        a,b = w[:32,s],w[32:64,s]
        sign = -1 if h//span%2 else 1
        w[64:96,s] = a+sign*b
        w[96:,s] = sign*a-b


def fixture(name,seed):
    if name in ("D18","D51"):
        row = next(t for t in catalog() if t["id"]==int(name[1:]))
        module,(x,) = load(row,seed,Path("level2"))
        gm = trace(module)
        first = gm(x)
        gm = fanout(gm)
        assert torch.equal(first,gm(x)[0])
        return gm,torch.rand_like(x),x
    kind,m,k,q,_ = MAIN.get(name,MAIN["wide"])
    torch.manual_seed(seed)
    model = Readers(kind,k,q).eval()
    if name in ("constrained","unconstrained"):
        projection_pair(model,name=="constrained")
        pilot,x = torch.randint(-128,129,(2,m,k)).float()/64
    else:
        if name in RUNS or name=="mixedpanels":
            structured(model,RUNS.get(name,256),name=="mixedpanels")
        pilot,x = torch.randn(2,m,k)
    return torch.fx.symbolic_trace(model),pilot,x


def experiment(name,seed,lib):
    gm,pilot,x = fixture(name,seed)
    refs = gm(x),copy.deepcopy(gm).double()(x.double())
    r = dict(name=name,seed=seed,shape=list(x.shape),input=digest(x,*gm.state_dict().values()),
             pilot=digest(pilot),forward=[],layouts={})
    if name in MAIN:
        r["fixture"] = digest(pilot,x,gm.fc.weight,gm.fc.bias)
        r["masks"] = [digest(getattr(gm,f"v{i}")) for i in range(MAIN[name][3])]
    if name in ("constrained","unconstrained"):
        r["fixture"] = digest(pilot,x,*[v for _,v in sorted(gm.state_dict().items())])
    start = now()
    graph = compile_demands(gm)
    search = ReadoutSearch(graph.folda_statistics,vector_plans=True)
    r["prepare_ns"] = now()-start
    q = search.count
    r["rank"] = search.space.width
    r["q"] = q
    start = now()
    # Preserve both previous optimizers, including split-group incumbents.
    meta = {}
    old = select(search,pilot,random.Random(seed+q),meta)
    r["legacy_ns"] = now()-start
    r["legacy"] = meta["plans"]
    groups = {}
    modes = {}
    def bind(key,fn,layout):
        g = copy.deepcopy(graph)
        g.folda_statistics = fn
        modes[key] = g
        groups[key] = layout
    for key in search.options(search.full):
        layout = "basis" if key in ("basis","split") else "direct"
        bind(key,search.build(((search.full,key),)),layout)
    legacy = {}
    for key,fn in old.items():
        tokens = meta["plans"][key]
        if len(tokens)==1:
            legacy[key] = dict(d="direct",v="vectors",b="basis",s="split")[tokens[0][0]]
        elif tokens==meta["plans"]["independent"] and "independent" in legacy:
            legacy[key] = legacy["independent"]
        else:
            bind(key,fn,key)
            legacy[key] = key
    start = now()
    additions = list(candidates(search,lib))
    r["lower_ns"] = now()-start
    for key,fn,panels in additions:
        layout = key.split(".")[0]
        slots = int(fn.desc[0,0]) if fn.indexed else 0
        macs = (sum((p.stop-p.start)*len(p.rows) for p in panels)+slots*q
                if slots else sum(p.macs for p in panels))
        r["layouts"][layout] = dict(slots=slots,lengths=[p.stop-p.start for p in panels],
              indices=[p.rows for p in panels],macs=macs,
              bytes=fn.packed.numel()*8+fn.desc.numel()*4)
        if slots:
            r["layouts"][layout]["map"] = [row[2:2+row[1]] for row in fn.desc[1:].tolist()]
        bind(key,fn,layout)
    # Price complete rewritten FX forwards on a different input. Mode tags
    # identify the algebraic layout even when multiple kernels implement it.
    start = now()
    winner,samples = price(modes,pilot,seed=seed+53)
    r["calibration_ns"] = now()-start
    r["calibration"] = samples
    r["groups"] = groups
    r["incumbent"] = legacy
    def pick(layouts,library=False):
        eligible = [key for key in modes if groups[key] in layouts and (not library or "." not in key)]
        return min(eligible,key=lambda key:median(samples[key][5:]))
    base = pick({"direct","basis","independent","folda"},True)
    no_sme = [key for key in modes if ".sme" not in key]
    r["plans"] = dict(neon=min(no_sme,key=lambda k:median(samples[k][5:])),legacy=legacy["folda"],library=base,
        independent=pick({"direct","independent"}),staged=pick({groups[base]}),
        global_best=pick({"direct","basis","independent","folda"}),
        immediate=pick(set(groups.values())-{"slots"}),auto=winner)
    def validate():
        errors = {}
        for key,fn in modes.items():
            try:
                errors[key] = check(fn(x),refs)
            except ArithmeticError as e:
                errors[key] = e.args[0]
        return errors
    r["pre"] = validate()
    rng = random.Random(seed)
    order = list(modes)
    for _ in range(WARM+ROUNDS):
        rng.shuffle(order)
        record = {}
        for key in order:
            fn = modes[key]
            start = now()
            y = fn(x)
            record[key] = now()-start
            del y
        r["forward"].append(record)
    r["post"] = validate()
    print(name,r["rank"],r["plans"],max(max(err) for err in r["post"].values()),flush=True)
    with Path(f"raw/{name}-{seed}.json").open("x") as f:
        json.dump(r,f,allow_nan=False)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("enable checks")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    lib = Kernels("tiles.dylib")
    seed = int(sys.argv[1])
    names = list(MAIN)+list(EXTRA) if seed in SEEDS else ["D18","D51"]
    assert seed in (*SEEDS,127,331,659) and "sme2" in lib.modes
    random.Random(seed).shuffle(names)
    with torch.inference_mode():
        for name in names:
            experiment(name,seed,lib)
