"""Joint optimizer evaluation on full FX forwards. No timings feed the solver."""
import copy
import os
from hashlib import sha256
import json
from random import Random
from statistics import mean
from time import perf_counter_ns as now
import sys

from joint_profile import ROOT,environment
sys.path.insert(0,str(ROOT/"experiments/paper"))
import torch
from measure import Readers,check,digest
from protocol import MAIN,SEEDS,WARM,ROUNDS
from folda.demand import compile_demands
from folda.demand_space import partition
from folda.demand_groups import ReadoutSearch
from folda.physical_cost import Surface
from folda.readout_joint import Planner

SWEEP = {f"r{q-1}k{k}":(384,k,q,q-1) for q in (4,6) for k in (64,128,256,512,1024,2048)}
LARGE = {"pairs8":(256,2048,8,4),"full8":(256,2048,8,8)}


def fixture(name,seed):
    torch.manual_seed(seed)
    if name in MAIN:
        kind,m,k,q,r = MAIN[name]
        model = Readers(kind,k,q).eval()
    else:
        m,k,q,r = {**SWEEP,**LARGE}[name]
        model = Readers("full",k,4).eval()
        a,b,c,d = (getattr(model,f"v{i}") for i in range(4))
        if name=="pairs8":
            masks = (a,b,c,d,a+b,c+d,a-b,c-d)
        elif name=="full8":
            masks = (a,b,c,d,*torch.randint(-3,4,(4,128)).float().div(8))
        elif q==4:
            masks = (a,b,c,a+b-c)
        else:
            e = torch.randint(-3,4,(128,)).float()/8
            masks = (a,b,c,d,e,a+b-c+d-e)
        model.q = q
        for i,v in enumerate(masks):
            if i<4:
                setattr(model,f"v{i}",v)
            else:
                model.register_buffer(f"v{i}",v)
    portable = os.environ.get("FOLDA_PAIRED")=="1"
    if portable:
        import numpy as np
        rng = np.random.Generator(np.random.PCG64(seed))
        # Use only integer draws and exact power-of-two scaling. Normal
        # samplers can depend on the host implementation of log/exp.
        raw = rng.integers(-(1<<23),1<<23,(2,m,k),dtype=np.int32)
        pilot,x = torch.from_numpy(raw.astype(np.float32)*np.float32(2.**-22))
    else:
        pilot,x = torch.randn(2,m,k)
    gm = torch.fx.symbolic_trace(model)
    data = dict(portable=portable,name=name,seed=seed,shape=[m,k],q=q,rank=r,forward=[],
                fixture=digest(pilot,x,gm.fc.weight,gm.fc.bias),
                masks=[digest(getattr(gm,f"v{i}")) for i in range(q)])
    return data,gm,x


def controls(planner):
    search = planner.search
    ids = search.full
    n,r = len(ids),search.space.width
    def best(group,width):
        opts = planner.prices(len(group),width)
        return (group,(width,min(opts,key=opts.get)))
    def total(schedule):
        return sum(planner.prices(len(g),w)[h] for g,(w,h) in schedule)
    # First choose partition and width with the two BLAS implementations.
    # Then give every chosen group access to the complete physical backend.
    _,lib = planner.solve("library")
    staged = tuple(best(g,w) for g,(w,_) in lib)
    # Lexicographic minimum of total executed width and predicted latency.
    # Any schedule contains <=n groups, so a unit of width always dominates.
    limit = 1+n*max(c for q in range(1,n+1) for w in range(1,q+1)
                    for c in planner.prices(q,w).values())
    _,minimum = partition(n,lambda g:((w*limit+c,(w,h)) for c,(w,h) in planner.choices(g)))
    assert sum(w for _,(w,_) in minimum)==r
    def restricted(accept):
        return partition(n,lambda g:((c,(w,h)) for c,(w,h) in planner.choices(g)
                                     if accept(g,h)))[1]
    options = dict(library=lib,staged=staged,rank=minimum,
                   no_za=restricted(lambda g,h:not h.startswith("pack")),
                   independent=planner.solve("direct")[1],whole=planner.solve(one_group=True)[1])
    prices = {w:planner.prices(n,w) for w in sorted({r,n})}
    # On the common rectangular subspace, the least-squares additive model
    # selects the smallest row and column means independently.
    common = sorted(set.intersection(*(set(p) for p in prices.values())))
    w = min(prices,key=lambda a:mean(prices[a][h] for h in common))
    h = min(common,key=lambda b:mean(row[b] for row in prices.values()))
    options["additive"] = ((ids,(w,h)),)
    options["coupled"] = min((((ids,(a,b)),) for a in prices for b in common),key=total)
    if "pack2" in prices[r]:
        options["fixed"] = ((ids,(r,"pack2")),)
    if n==8:
        options["cap6"] = restricted(lambda g,h:len(g)<=6 or h in ("mm","mv"))
        options["halves"] = tuple(best(g,search.subspace(g).width) for g in (ids[:4],ids[4:]))
    return options


def label(schedule):
    return "+".join("".join(map(str,g))+f".{w}.{h}" for g,(w,h) in schedule)


def execute(name,seed,engines,surface):
    row,gm,x = fixture(name,seed)
    refs = gm(x),copy.deepcopy(gm).double()(x.double())
    start = now()
    graph = compile_demands(gm,no_blas=row['portable'])
    search = ReadoutSearch(graph.folda_statistics,vector_plans=True)
    row["common_ns"] = now()-start
    assert search.count==row["q"] and search.space.width==row["rank"]
    start = now()
    planner = Planner(search,x,engines,surface)
    predicted,chosen = planner.solve()
    row["solve_ns"] = now()-start
    start = now()
    selected = planner.build(chosen)
    row["build_ns"] = now()-start
    options = dict(joint=chosen,**controls(planner))
    if row["portable"]:
        native = Planner(search,x,engines,surface,native_only=True)
        options["native"] = native.certified()[1]
        options["native_independent"] = native.solve("direct")[1]
    row["plans"] = {key:label(v) for key,v in options.items()}
    row["predicted_ns"] = predicted
    schedules = dict.fromkeys(options.values())
    for cost,key in planner.choices(search.full):
        schedules[((search.full,key),)] = None
    programs = {}
    for schedule in schedules:
        g = copy.deepcopy(graph)
        g.folda_statistics = selected if schedule==chosen else planner.build(schedule)
        programs[label(schedule)] = g

    def validate():
        errors = {}
        for key,fn in programs.items():
            try:
                errors[key] = check(fn(x),refs)
            except ArithmeticError as e:
                errors[key] = e.args[0]
        return errors

    row["pre"] = validate()
    keys,rng = list(programs),Random(seed+107)
    for _ in range(WARM+ROUNDS):
        rng.shuffle(keys)
        t = {}
        for key in keys:
            fn = programs[key]
            start = now()
            out = fn(x)
            t[key] = now()-start
            del out
        row["forward"].append(t)
    row["post"] = validate()
    return row


if __name__=="__main__":
    folder,engines = environment()
    src = (folder/"profile.json").read_bytes()
    surface = Surface(json.loads(src))
    path = folder/"runs"
    path.mkdir()
    with torch.inference_mode():
        for seed in SEEDS:
            names = [*MAIN,*SWEEP,*LARGE]
            Random(seed+109).shuffle(names)
            for name in names:
                row = execute(name,seed,engines,surface)
                row["profile"] = sha256(src).hexdigest()
                with (path/f"{name}-{seed}.json").open("x") as f:
                    json.dump(row,f,allow_nan=False,separators=(",",":"))
            print(seed,"done",flush=True)
