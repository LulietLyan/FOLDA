"""Matched FX inputs for block demand / layout / thread placement."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
from random import Random
from time import perf_counter_ns as now
import sys

import numpy as np
import torch
from torch import nn,fx

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"compiler"))
from folda.head_joint import HeadSearch,compile_heads,policies

LIB = "heads/native.so"
SEEDS = (19417,19447,19469,19489,19501)
CASES = {
    # M, K, heads, channels per head, block rank
    "within":(256,1024,4,8,3),
    "boundary":(256,1024,4,9,3),
    "small":(128,1024,6,6,3),
    "short":(256,128,6,16,3),
    "medium":(256,1024,6,16,3),
    "long":(256,4096,6,16,3),
    "aligned":(256,1024,6,32,3),
    "tail":(193,1025,6,11,3),
    "eight":(512,1024,8,12,4),
    "full":(352,1024,3,64,3),
    "near":(256,1024,4,9,4),
}


class Multi(nn.Module):
    def __init__(self,w,b):
        super().__init__()
        self.heads = nn.ModuleList()
        for weight,bias in zip(w,b):
            head = nn.Linear(weight.size(1),weight.size(0))
            head.weight.copy_(weight)
            head.bias.copy_(bias)
            self.heads.append(head)

    def forward(self,x):
        return tuple(layer(x) for layer in self.heads)


def create(name,seed):
    m,k,q,d,rank = CASES[name]
    rng = np.random.Generator(np.random.PCG64(seed))
    def sample(size,power,scale):
        return torch.from_numpy(rng.integers(-(1<<power),1<<power,size,dtype=np.int32)
                                .astype(np.float32)*np.float32(2.**-scale))
    base = sample((3 if name=="near" else rank,d,k),5,11)
    a,b,c = base[:3]
    branches = [*base,a+b-c,a+c,b-c]
    if name=="eight":
        branches.append(a-b+c+base[3])
    w = torch.stack(branches[:q])
    if name=="near":
        w[-1,-1,-1] += 2.**-20
    bias = sample((q,d),7,10)
    pilot,validation,test = sample((3,m,k),23,22)
    digest = hashlib.sha256()
    for x in (w,bias,pilot,validation,test):
        digest.update(x.numpy())
    return fx.symbolic_trace(Multi(w,bias).eval()).eval(),pilot,validation,test,digest.hexdigest()


def references(gm,x):
    return torch.stack(gm(x)),torch.stack(deepcopy(gm).double()(x.double()))


def errors(fn,x,refs):
    y = fn(x)
    if any(t.dtype!=torch.float32 or not t.is_contiguous() for t in y):
        raise ValueError("output layout")
    y = torch.stack(y)
    if y.shape!=refs[0].shape:
        raise ValueError("output shape")
    return [float((y.double()-ref.double()).abs().max()) for ref in refs]


def stress():
    # 4096 ((1+2^-24)-1) rounds to zero after an FP32 basis projection.
    w = torch.zeros(3,8,64)
    w[:2,:,0] = 1
    w[0,:,1] = 2.**-24
    w[2] = (w[0]-w[1])*4096
    x = torch.ones(32,64)
    gm = fx.symbolic_trace(Multi(w,torch.zeros(3,8)).eval()).eval()
    refs = references(gm,x)
    search = HeadSearch(gm,x,LIB)
    e = {key:errors(fn,x,refs) for key,fn in search.programs.items()}
    fn,meta = compile_heads(gm,x,x,LIB)
    assert fn is not gm and meta["selected"].startswith("3.")
    assert all(max(v)>=1e-4 if key.startswith("2.") else max(v)<1e-4 for key,v in e.items())
    return dict(errors=e,selected=meta["selected"],rejected=meta["rejected"])


def run(name,seed):
    gm,pilot,validation,x,digest = create(name,seed)
    search = HeadSearch(gm,pilot,LIB)
    r = search.meta
    assert r["rank"]==CASES[name][-1]
    r.update(name=name,seed=seed,digest=digest)
    search.tune(pilot,seed=seed+33)
    start = now()
    vr = references(gm,validation)
    methods = search.programs
    r["gate"] = {a:errors(f,validation,vr) for a,f in methods.items()}
    r["gate_ns"] = now()-start
    eligible = {a for a,v in r["gate"].items() if max(v)<1e-4}
    r["accepted"] = policies(r["pilot"],eligible,search.q)
    # Only now open the held-out input. Never update choices on these samples.
    refs = references(gm,x)
    r["pre"] = {a:errors(f,x,refs) for a,f in methods.items()}
    keys = list(methods)
    rng = Random(seed+79)
    times = {a:[] for a in keys}
    for _ in range(5+25):
        rng.shuffle(keys)
        for key in keys:
            fn = methods[key]
            t = now()
            y = fn(x)
            times[key].append(now()-t)
            del y
    r["times"] = times
    r["post"] = {a:errors(f,x,refs) for a,f in methods.items()}
    if seed==SEEDS[0]:
        fn,meta = compile_heads(gm,pilot,validation,LIB)
        assert fn is not gm
        r["compiled"] = [meta["selected"],*errors(fn,x,refs)]
    return r


if __name__=="__main__":
    if not __debug__:
        raise ValueError("assertions required")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if sys.platform=="linux":
        assert len(os.sched_getaffinity(0))==4
    with torch.inference_mode(),open("heads/runs.jsonl","x") as out:
        meta = dict(torch=str(torch.__version__),numpy=np.__version__,stress=stress())
        Path("heads/meta.json").write_text(json.dumps(meta,allow_nan=False))
        print("stress",meta["stress"])
        for seed in SEEDS:
            names = list(CASES)
            Random(seed+91).shuffle(names)
            for name in names:
                r = run(name,seed)
                print(json.dumps(r,allow_nan=False,separators=(",",":")),file=out,flush=True)
                print(seed,name,r["accepted"]["joint"],flush=True)
