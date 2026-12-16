"""Train once, freeze zero-trial schedules, then measure competing policies."""
import ctypes as ct
import json
from pathlib import Path
from random import Random
import sys
from time import perf_counter_ns as now,process_time_ns

import numpy as np

from range_run import LIB,TILE,Fixture,save,WORKERS,SLOT,HEADS,GROUPS,DIM,I,P
from transfer_policy import (TRAIN,TEST,LAYOUT,domain,probes,fit_profile,compile_plans,
                             legacy,winner,catalog)


class View(ct.Structure):
    _fields_ = [(name,I) for name in ("flags","keys","pitch")]+[(k,P) for k in "mqkvy"]


LIB.range_view.argtypes = LIB.range_run.argtypes+[ct.POINTER(View)]
LIB.range_view.restype = None


class Replay(Fixture):
    def __init__(self,n,held=False):
        super().__init__(n,Path("heldout") if held else None)
        _,q,k,v,_ = self.data
        pad = LAYOUT.mask_quantum
        keys = ((n+pad-1)//pad)*pad
        pitch = keys+pad  # ctx=n+256, rounded up in this ggml configuration
        self.mask = np.where(np.arange(keys)[None,:]<=np.arange(n)[:,None],0,-np.inf).astype("f")
        self.q = q.transpose(1,0,2).reshape(n,HEADS,GROUPS,DIM).transpose(0,2,1,3).copy()
        self.k = np.full((keys,GROUPS,DIM),np.nan,"f")
        self.k[:n] = k.transpose(1,0,2)
        self.v = np.full((GROUPS,DIM,pitch),np.nan,"f")
        self.v[:,:,:n] = v.transpose(0,2,1)
        self.y = np.empty((GROUPS,HEADS,n,DIM),"f")
        self.view = View(0,keys,pitch,*(x.ctypes.data for x in (self.mask,self.q,self.k,self.v,self.y)))

    def bench(self,team,plans,seed,reps,flags=(15,),audit_cpu=False):
        start = now()
        args,keep = {},[]
        for x in plans:
            p = x["pipeline"]
            plan = self.d.lower(x["cuts"],p)
            steps,tiles = (np.array(plan[k],dtype="i",order="C") for k in ("steps","tiles"))
            keep.extend((steps,tiles))
            for stage in flags:
                key = x["name"]+(":"+str(stage) if len(flags)>1 else "")
                args[key] = (stage+16*x["bank"],(team,self.d.tokens,GROUPS,HEADS,DIM,len(steps),p,
                             steps.ctypes.data,tiles.ctypes.data,*self.ptrs,ct.byref(self.view)))
        keys = list(args)
        rng = Random(seed)
        values = {k:[] for k in keys}
        cpu = {k:[] for k in keys}
        errors = {k:[] for k in keys}
        for i in range(reps+4):
            rng.shuffle(keys)
            for key in keys:
                stage,a = args[key]
                self.view.flags = stage
                check = i in (0,reps+3)
                if check:
                    (self.y if stage&8 else self.output).fill(np.nan)
                if audit_cpu:
                    before = process_time_ns()
                t = now()
                LIB.range_view(*a)
                elapsed = now()-t
                if audit_cpu and not check:
                    cpu[key].append(process_time_ns()-before)
                if check:
                    result = self.y.transpose(0,2,1,3).reshape(self.output.shape) if stage&8 else self.output
                    errors[key].extend(float(np.max(np.abs(result-r))) for r in self.refs)
                else:
                    values[key].append(elapsed)
        record = dict(n=self.d.tokens,digest=self.digest,seed=seed,times=values,errors=errors,ns=now()-start)
        if audit_cpu:
            record["cpu"] = cpu
        if not all(0<=e<1e-4 for es in errors.values() for e in es):
            Path(f"sweep/failed-{seed}.json").write_text(json.dumps(record))
            raise ArithmeticError("accuracy gate")
        return record


def main(team,prior=None):
    start = now()
    rows = []
    for n in TRAIN:
        f = Replay(n)
        rows.append(f.bench(team,list(probes(f.d)),81000+n,5))
        print("trained",n,flush=True)
    profile = fit_profile(rows,TILE)
    train_ns = now()-start
    save("training",dict(rows=rows,profile=profile,ns=train_ns))
    frozen = {}
    for n in TEST:
        start = now()
        menu,short = compile_plans(domain(n,TILE),profile)
        frozen[n] = dict(menu=menu,short=[p["name"] for p in short],solve_ns=now()-start)
        print("prediction",n,menu[0],frozen[n]["short"],flush=True)
    save("predicted",frozen)
    if not prior:
        return
    # No target fixture, old calibration or timing is needed above this line.
    prev = json.loads((Path(prior)/"prices.json").read_bytes())
    if prev["tile"]!=TILE:
        raise ValueError("incompatible previous profile")
    save("prior",prev)
    trials = {}
    for n in TEST:
        start = now()
        f = Replay(n,True)
        ref_ns = now()-start
        menu = frozen[n]["menu"]
        short = [x for x in menu if x["name"] in frozen[n]["short"]]
        challenge = f.bench(team,short,82000+n,7) if len(short)>1 else None
        old = legacy(f.d,prev["rates"])
        flat = f.bench(team,old,83000+n,7,(0,))
        full = f.bench(team,old,84000+n,7)
        choices = dict(zero=menu[0]["name"],screen=winner(short,challenge) if challenge else menu[0]["name"],
                       flat=winner(old,flat),full=winner(old,full))
        trials[n] = dict(choices=choices,flat=flat,full=full,challenge=challenge,ref_ns=ref_ns)
        print("choices",n,choices,flush=True)
    save("trials",trials)
    for n in TEST:
        f = Replay(n,True)
        menu = frozen[n]["menu"]
        old = legacy(f.d,prev["rates"])
        modes,aliases = catalog(menu,old)
        result = f.bench(team,list(modes.values()),85000+n,15)
        # Same geometry and original layout in all five stages.
        matched = [x for x in old if x["name"].startswith("oldfree")]
        ablation = f.bench(team,matched,86000+n,15,(0,1,3,7,15))
        save(str(n),dict(result=result,ablation=ablation))
        print("tested",n,len(modes),flush=True)


if __name__=="__main__":
    team = LIB.range_team(WORKERS,SLOT,HEADS*max(TRAIN+TEST))
    try:
        main(team,*sys.argv[1:])
    finally:
        LIB.range_release(team)
