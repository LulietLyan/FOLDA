"""Independent calibration and disjoint requests. Timings in microseconds per request."""
import ctypes as ct
import gc
import json
import math
from pathlib import Path
import random
import statistics
import sys
from time import perf_counter_ns

import torch
import torch.nn.functional as F
from indexed import Projection, compose, factor

lib = ct.CDLL("./kernel.so")
lib.init()
lib.run.argtypes = [ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int,ct.c_int,ct.c_float,ct.c_int,ct.c_int,ct.c_int]
lib.run.restype = ct.c_double
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
CAL = 2017


def reference(data, ids):
    x = data["word"][ids.long()] + data["seg"][0] + data["pos"][:len(ids)]
    h = F.layer_norm(x, (x.shape[-1],), data["gamma"], data["beta"], data["eps"])
    if "a" in data:
        h = F.linear(h, data["a"].T, data["offset"])
    qkv = torch.cat([F.linear(h,w.T,b) for w,b in zip(data["w"].chunk(3,1),data["b"].chunk(3))],1)
    return h, qkv


def plan(kind, data, train):
    start = perf_counter_ns()
    w, b = data["w"], data["b"]
    u = v = bias = slots = None
    mode = 0
    if kind != "direct":
        path = [Projection(w,b)]
        if "a" in data:
            path.insert(0, Projection(data["a"],data["offset"]))
        combined = compose([path])
        w,b = combined.weight.float(), combined.bias.float()
        mode = 1
        if kind != "compose":
            selected = None
            if kind != "full":
                freq = torch.bincount(train.long().flatten(), minlength=len(data["word"]))
                selected = torch.argsort(freq, descending=True, stable=True)[:int(kind)]
            maps = (data["word"], data["pos"].double()+data["seg"][0].double())
            result = factor(maps,data["gamma"],data["beta"],combined,
                            frozen=True,reassociate=True,selected=selected)
            (u,v),bias,slots = result.tables,result.bias,result.slots
            mode = 2
    overhead = (perf_counter_ns()-start)*.001
    # Static payload counts coefficients needed at run time, excluding shared input weights.
    static = sum(x.nbytes for x in [u,v,bias,slots] if x is not None)
    if "a" in data and mode in (1,2) and kind!="full":
        static += w.nbytes+b.nbytes
    return dict(mode=mode,params=[w,b,u,v,bias,slots],static=static,setup=overhead)


class Native:
    def __init__(self, data, n, p):
        self.d,self.h = d,h = data["word"].size(1), data["w"].size(0)
        assert d%8==0 and n<=len(data["pos"]) and ("a" in data or h==d)
        self.n,self.eps,self.mode = n,data["eps"],p["mode"]
        self.slots = p["params"][-1]
        self.out = (torch.empty(n,h), torch.empty(n,3*h))
        e = torch.empty(n,d) if "a" in data else self.out[0]
        keys = ["word","pos","seg","gamma","beta","a","offset"]
        self.arrays = [data.get(k) for k in keys]+p["params"]+[e,*self.out,torch.empty(n,d),
                                                            torch.empty(n,3*h),torch.empty(n,dtype=torch.int32)]
        assert all(x is None or x.is_contiguous() and x.dtype in (torch.float32, torch.int32)
                   for x in self.arrays)
        self.ptr = (ct.c_void_p*len(self.arrays))(*(x.data_ptr() if x is not None else None for x in self.arrays))

    def run(self, ids, reps=1):
        return lib.run(self.ptr, ids.data_ptr(), self.n, self.d, self.h, self.eps, self.mode,
                       ids.numel()//self.n,reps)


class Eager:
    def __init__(self, data):
        self.data = data

    def run(self, ids, reps=1):
        rows = ids.unbind() if ids.dim()==2 else [ids]
        start = perf_counter_ns()
        for _ in range(reps):
            for row in rows:
                self.out = reference(self.data,row)
        return (perf_counter_ns()-start)*.001/(len(rows)*reps)


def error(a,b):
    diff = float((a.double()-b.double()).abs().max())
    if not math.isfinite(diff):
        raise ArithmeticError("non-finite output")
    return diff


def verify(plans, ids, x, x64, suffix, suffix64):
    result = []
    for i,row in enumerate(ids):
        refs = [reference(data,row) for data in (x,x64)]
        end = [fn(*r) for fn,r in zip((suffix,suffix64),refs)]
        for name,op in plans.items():
            op.run(row)
            h,q = (t.clone() for t in op.out)
            op.run(row)
            assert torch.equal(h,op.out[0]) and torch.equal(q,op.out[1])
            err = [[error(h,u),error(q,v)] for u,v in refs]
            record = dict(method=name,request=i,prefix=err)
            if end:
                y = suffix(h,q)
                record.update(encoder=[error(y,r) for r in end],ref_gap=error(*end))
            result.append(record)
    return result


def measure(plans, ids, rng, suffix, rounds):
    records = []
    steps = [(name,op) for name,op in plans.items()]
    if suffix:
        for _,op in steps:
            op.run(ids[0])
            suffix(*op.out)
    else:
        reps = {name:max(1,min(128,math.ceil(1500/(len(ids)*op.run(ids))))) for name,op in steps}
    for r in range(rounds):
        rng.shuffle(steps)
        for name,op in steps:
            if suffix:
                row = ids[r%len(ids)]
                start = perf_counter_ns()
                op.run(row)
                suffix(*op.out)
                us = (perf_counter_ns()-start)*.001
            else:
                us = op.run(ids,reps[name])
            records.append([r,name,us,1 if suffix else reps[name]])
    return records


def choose(plans, benchmark, checks, horizon):
    eligible = []
    for name in plans:
        rows = [x for x in checks if x["method"]==name]
        if any(max([*sum(x["prefix"],[]), *x.get("encoder",[])])>=1.e-4 for x in rows):
            continue
        time = statistics.median(t for _,k,t,_ in benchmark if k==name)
        eligible.append((time+plans[name]["setup"]/horizon,name))
    return min(eligible)[1] if eligible else None


@torch.inference_mode()
def study(tag,quick):
    x = torch.load(tag+".pt",weights_only=True)
    x64 = {k:t.double() if isinstance(t,torch.Tensor) else t for k,t in x.items()}
    suffix = torch.jit.load(tag+".jit").eval()
    suffix64 = torch.jit.load(tag+".jit").eval().double()
    corpus = {k:torch.tensor(v,dtype=torch.int32) for k,v in json.loads(Path(tag+".ids.json").read_text()).items()}
    assert all(a.min()>=0 and a.max()<len(x["word"]) and a.is_contiguous() for a in corpus.values())
    train = torch.cat([a.flatten() for key,a in corpus.items() if key.startswith(str(CAL)+"_")])
    kinds = ["direct"]+(["compose"] if "a" in x else [])+["512","full"]
    static = {}
    for kind in kinds:
        times = []
        for repeat in range(1 if quick else 3):
            p = plan(kind,x,train)
            times.append(p["setup"])
            if repeat==0:
                static[kind]=p
            del p
        static[kind].update(setup=statistics.median(times),samples=times)
    config = {k:{f:p[f] for f in ("setup","static","samples")} for k,p in static.items()}
    Path("raw",tag+".json").write_text(json.dumps(config,indent=2))
    print(tag,config,flush=True)
    gc.collect()
    for n in ([128] if quick else [32,128,512]):
        ops = {name:Native(x,n,p) for name,p in static.items()}
        ops["eager"] = Eager(x)
        for seed in ([CAL] if quick else [CAL,2027,2029,2039,2053,2063]):
            ids = corpus[f"{seed}_{n}"]
            rng = random.Random(seed*1000+n)
            started = perf_counter_ns()
            checks = verify(ops,ids,x,x64,suffix,suffix64)
            verify_us = (perf_counter_ns()-started)*.001
            hit = float((ops["512"].slots[ids.long()]>=0).float().mean())
            started = perf_counter_ns()
            bench = measure(ops,ids,rng,None,15)
            bench_us = (perf_counter_ns()-started)*.001
            if seed==CAL:
                t0 = perf_counter_ns()
                policy = {str(h):choose(static,bench,checks,h) for h in [1000,100000,math.inf]}
                search_us = (perf_counter_ns()-t0)*.001
            end = measure(ops,ids,rng,suffix,5 if quick else 16)
            out = dict(seed=seed,n=n,tag=tag,hit=hit,checks=checks,prefix=bench,encoder=end,
                       policy=policy,selection_us=search_us,verify_us=verify_us,bench_us=bench_us)
            Path("raw",f"{tag}_{seed}_{n}.json").write_text(json.dumps(out))
            print(tag,n,seed,policy,
                  [(name,round(statistics.median(t for _,k,t,_ in bench if k==name),2),
                    "%.2g"%max(max(sum(v["prefix"],[])) for v in checks if v["method"]==name),
                    "%.2g"%max(max(v["encoder"]) for v in checks if v["method"]==name and "encoder" in v))
                   for name in kinds],flush=True)


if __name__ == "__main__":
    print(torch.__version__,torch.get_num_threads())
    for tag in ("tiny","mini","albert"):
        study(tag,sys.argv[1]=="quick")
