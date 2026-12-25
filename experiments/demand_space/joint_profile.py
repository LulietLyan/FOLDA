"""Profile physical signatures on independent data, without compiling test graphs."""
import argparse
import json
from pathlib import Path
from random import Random
import sys
from time import perf_counter_ns as now
from types import SimpleNamespace

import torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"compiler"))
from folda.demand import Statistics
from folda.readout_tiles import price
from folda.readout_joint import Engines,operator

M = (32,160,512)
K = (32,96,384,768,1536,3072,4096)
SEED = 23917


def environment():
    p = argparse.ArgumentParser()
    p.add_argument("--folder",type=Path,required=True)
    p.add_argument("--tag",required=True)
    p.add_argument("--asimd")
    p.add_argument("--sve")
    p.add_argument("--streaming")
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError("requires assertions")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    return args.folder,Engines(args.tag,asimd=args.asimd,sve=args.sve,streaming=args.streaming)


def point(m,k,q,engines):
    x = torch.randn(m,k)
    programs = {}
    refs = {}
    for w in range(1,q+1):
        # Construct exactly dependent dyadic rows outside the timed region.
        e = torch.randint(-32,33,(w,k)).double()/4096
        e[:,:w] = torch.eye(w,dtype=torch.double)/32
        d = torch.cat([torch.eye(w,dtype=torch.double),torch.randint(-2,3,(q-w,w)).double()])
        p = torch.cat([d @ e,torch.randn(q,1).double()],1)
        module = Statistics(p,(False,)*q,None).eval()
        space = SimpleNamespace(width=w,decoder=d.tolist(),selected=tuple(range(w)))
        refs[w] = (x.double()@p[:,:-1].t()+p[:,-1]).t()
        for rule in engines.rules:
            if rule.accepts(m,k,q,w):
                programs[f"{w}.{rule.name}"] = operator(module,space,w,rule.name,engines)
    errors = []
    for name,fn in programs.items():
        v = torch.stack(fn(x))
        w = int(name.split(".")[0])
        errors.append(float((v.double()-refs[w]).abs().max()))
    assert all(0<=e<1e-4 for e in errors)
    _,samples = price(programs,x,warm=4,trials=13,seed=SEED+m+k+q)
    return dict(m=m,k=k,q=q,error=max(errors),ns=samples)


if __name__=="__main__":
    folder,engines = environment()
    folder.mkdir(exist_ok=True)
    torch.manual_seed(SEED)
    todo = [(m,k,q) for m in M for k in K for q in range(1,9)]
    Random(SEED).shuffle(todo)
    data = dict(signature=engines.signature(),seed=SEED,warm=4,trials=13,points=[])
    start = now()
    with torch.inference_mode():
        for i,shape in enumerate(todo):
            data["points"].append(point(*shape,engines))
            if (i+1)%24==0:
                print(i+1,"of",len(todo),round((now()-start)/1e9,2),"seconds",flush=True)
    data["profile_ns"] = now()-start
    with (folder/"profile.json").open("x") as f:
        json.dump(data,f,allow_nan=False,separators=(",",":"))
