"""Price, freeze and independently test integer attention partitions."""
import argparse
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter_ns as now

import numpy as np

from range_policy import (ROOT,TRAIN,TEST,WORKERS,GROUPS,HEADS,DIM,SLOT,
                          domain,probes,train,finalists,pick,catalog,generate)

OUT = Path("sweep")
I,P = ct.c_int,ct.c_void_p
LIB = ct.CDLL(str((OUT/"native.so").resolve()))
LIB.range_team.argtypes,LIB.range_team.restype = [I]*3,P
LIB.range_release.argtypes,LIB.range_release.restype = [P],None
LIB.range_run.argtypes,LIB.range_run.restype = [P]+[I]*6+[P]*7,None
TILE = max(8,2*LIB.folda_sme_lanes())


def save(name,data):
    with (OUT/(name+".json")).open("x") as f:
        json.dump(data,f,separators=(",",":"),allow_nan=False)


class Fixture:
    def __init__(self,n,capture=None):
        self.d = domain(n,TILE)
        source = n if capture else (128 if n==128 else 512)
        def read(key,count):
            t = np.fromfile((capture or ROOT/"inputs")/f"{source}-0-{key}.bin",dtype="f")
            return t.reshape(GROUPS,count*source,DIM)[:,:count*n].copy()
        q,k,v,y = (read(key,count) for key,count in zip("qkvy",(HEADS,1,1,HEADS)))
        self.output = np.empty_like(y)
        ranges = np.zeros((n*HEADS,2),"i")
        ranges[:,1] = np.arange(n*HEADS)//HEADS+1
        self.data = (ranges,q,k,v,self.output)
        self.ptrs = [x.ctypes.data for x in self.data]
        h = sha256()
        for t in (q,k,v,y):
            assert np.isfinite(t).all()
            h.update(t)
        self.digest = h.hexdigest()
        self.refs = [y]
        for tp in ("f","d"):
            z = np.einsum("gik,gjk->gij",q.astype(tp),k.astype(tp),optimize=False)/np.dtype(tp).type(DIM**.5)
            assert np.isfinite(z).all()
            z[:,np.arange(n)[None,:]>=ranges[:,1:]] = -np.inf
            z = np.exp(z-z.max(2,keepdims=True))
            result = np.einsum("gij,gjk->gik",z/z.sum(2,keepdims=True),v.astype(tp),optimize=False)
            assert np.isfinite(result).all()
            self.refs.append(result)

    def measure(self,team,plans,seed,count):
        args,keep = {},[]
        for name,(p,plan) in plans.items():
            steps,tiles = [np.array(plan[k],dtype="i",order="C") for k in ("steps","tiles")]
            assert plan["extent"]<=4*SLOT*(p+1)
            assert steps.shape[1]==5 and tiles.shape[1]==4
            keep.extend((steps,tiles))
            args[name] = (team,self.d.tokens,GROUPS,HEADS,DIM,len(steps),p,
                          steps.ctypes.data,tiles.ctypes.data,*self.ptrs)
        rng = Random(seed)
        keys = list(args)
        values = {key:[] for key in keys}
        errors = {}
        for iteration in range(count):
            rng.shuffle(keys)
            for key in keys:
                a = args[key]
                validate = iteration==0 or iteration==count-1
                if validate:
                    self.output.fill(np.nan)
                start = now()
                LIB.range_run(*a)
                elapsed = now()-start
                if validate:
                    errors.setdefault(key,[]).extend(float(np.max(np.abs(self.output-ref))) for ref in self.refs)
                else:
                    values[key].append(elapsed)
        return dict(n=self.d.tokens,digest=self.digest,seed=seed,times=values,errors=errors)


def main(team,lengths,validate):
    print("tile",TILE,"numpy",np.__version__,flush=True)
    train_rows = []
    start = now()
    for n in TRAIN:
        f = Fixture(n)
        plans = {f"{p}-{h}":(p,f.d.lower(f.d.uniform(h),p)) for p in (0,1) for h in probes(f.d)}
        record = f.measure(team,plans,71000+n,2+2+5)
        assert all(0<=e<1.e-4 for row in record["errors"].values() for e in row)
        train_rows.append(record)
        print("train",n,len(plans),flush=True)
    rates = train(train_rows,TILE)
    save("prices",dict(training=train_rows,rates=rates,tile=TILE,calibration_ns=now()-start,numpy=np.__version__))
    # All choices frozen before any exhaustive measurement.
    frozen = {}
    for n in lengths:
        f = Fixture(n)
        start = now()
        menu = finalists(f.d,rates)
        plans = {p["name"]:(p["pipeline"],f.d.lower(p["cuts"],p["pipeline"])) for p in menu}
        priced = now()
        trial = f.measure(team,plans,72000+n,2+2+7)
        choice = pick(menu,trial)
        frozen[n] = dict(menu=menu,trial=trial,choice=choice["name"],solve_ns=priced-start,pilot_ns=now()-priced)
        print("choice",n,choice["name"],choice["cuts"],flush=True)
    save("frozen",frozen)
    if not validate:
        return
    old = {t["shape"][0]:t for t in json.loads((ROOT/"experiments/native/schedules.json").read_bytes())["tests"]
           if len(t["shape"])==5}
    for n in lengths:
        f = Fixture(n)
        row = frozen[n]
        entries = catalog(f.d,row["menu"],old.get(n))
        plans,alias = generate(f.d,entries,old.get(n))
        start = now()
        # All integer heights are independently timed. Do not use these
        # measurements to revise the frozen plan.
        sweep = f.measure(team,plans,73000+n,2+1+5)
        valid = [k for k in plans if all(0<=x<1.e-4 for x in sweep["errors"][k])]
        top = sorted(valid,key=lambda k:median(sweep["times"][k][1:]))[:6]
        extra = [alias[k] for k in entries if not k.startswith("h")]
        subset = {k:plans[k] for k in dict.fromkeys(top+extra)}
        confirm = f.measure(team,subset,74000+n,2+3+19)
        save(str(n),dict(sweep=sweep,confirm=confirm,validation_ns=now()-start))
        print("sweep",n,len(valid),len(plans),top[0],alias[row["choice"]],round((now()-start)*1e-9,2),flush=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("requires assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--select-only",type=int,nargs="*",metavar="N",
                        help="stop before validation scans, optionally specify lengths from the capture")
    args = parser.parse_args()
    lengths = tuple(args.select_only or TEST)
    if min(lengths)<1 or max(lengths)>512 or len(set(lengths))!=len(lengths):
        parser.error("expected distinct lengths in [1,512] for this input fixture")
    team = LIB.range_team(WORKERS,SLOT,HEADS*max(TRAIN+lengths))
    try:
        main(team,lengths,args.select_only is None)
    finally:
        LIB.range_release(team)
