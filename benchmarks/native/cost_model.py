"""Independent physical calibration. Inputs and exact dimensions are fixed in advance."""
import hashlib
import json
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter_ns as now
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"compiler"))
from folda.arena import Device,Bank,describe
from folda.head_space import HeadPlan
from folda.graph_cost import train,options

# M, K, q, D, selected blocks. Training and evaluation share no M,K pair.
TRAIN = [
    (16,128,2,8,1),(33,256,3,24,3),(64,768,4,9,3),(65,1024,2,32,2),
    (96,320,1,64,1),(128,128,5,13,4),(129,512,3,21,2),(128,2048,4,32,4),
    (128,4096,6,8,4),(160,1024,1,128,1),(192,128,6,24,3),(193,768,4,40,2),
    (224,3072,5,16,4),(256,96,3,64,2),(256,512,3,32,3),(256,1536,6,16,3),
    (256,2560,3,48,3),(288,1024,7,12,7),(320,256,4,16,1),(352,1024,3,64,3),
    (384,512,2,92,2),(384,2048,6,24,4),(512,1024,8,16,5),(512,4096,4,12,3),
    (128,256,3,16,2),(192,48,3,32,3),(256,64,2,64,2),(384,32,4,16,2),
]
TEST = [
    (48,384,3,14,2),(88,1152,4,25,4),(112,2048,6,14,3),(160,768,5,24,4),
    (192,1024,3,48,3),(223,513,6,15,5),(256,1024,6,16,4),(256,4096,6,16,3),
    (304,192,2,40,2),(352,1536,4,32,3),(416,2560,4,24,2),(480,64,4,32,4),
]


def fixture(spec,seed):
    m,k,q,d,w = spec
    rng = np.random.Generator(np.random.PCG64(seed))
    def sample(shape,scale):
        return torch.from_numpy(rng.integers(-32,32,shape,dtype=np.int32).astype("f")*np.float32(scale))
    base = sample((w,d,k),2.**-11)
    decoder = torch.eye(q,w,dtype=torch.float32)
    for j in range(w,q):
        decoder[j,j%w] = -1.
        if w>1:
            decoder[j,(j+1)%w] = 1.
    weights = (decoder[:,:,None,None]*base[None,:,:,:]).sum(1)
    b = sample((q,d),2.**-9)
    x = torch.from_numpy(rng.integers(-2**23,2**23,(m,k),dtype=np.int32).astype("f")*np.float32(2.**-23))
    plan = HeadPlan(tuple(range(w)),tuple(tuple(map(int,row)) for row in decoder.tolist()))
    return weights,b,x,plan


def point(device,spec,seed,holdout):
    m,k,q,d,w = spec
    weights,b,x,plan = fixture(spec,seed)
    digest = hashlib.sha256()
    for t in (weights,b,x):
        digest.update(t.numpy())
    shape = describe(m,k,d,plan)
    modes = shape.modes(device.tile,device.sme,device.workers)
    arena = torch.empty(max(shape.size(device.tile,a)[1] for a in modes.values())//4)
    ids = tuple(range(q))
    pack = []
    for _ in range(5):
        start = now()
        block = Bank(device,m,weights,b,ids,plan)
        pack.append(now()-start)
        del block
    block = Bank(device,m,weights,b,ids,plan)
    refs = [torch.stack([torch.nn.functional.linear(x.to(tp),v.to(tp),c.to(tp))
                         for v,c in zip(weights,b)]) for tp in (torch.float32,torch.float64)]
    def errors():
        result = {}
        for key,args in modes.items():
            y = torch.stack(block.run(x,arena,args))
            result[key] = [float((y.double()-z.double()).abs().max()) for z in refs]
        return result
    before = errors()
    bad = arena[:shape.size(device.tile,modes["cpu1"])[1]//4-1]
    try:
        block.run(x,bad,modes["cpu1"])
    except RuntimeError as exc:
        assert exc.args[-1]==-5
    else:
        raise AssertionError("missing workspace guard")
    forward = {key:[] for key in modes}
    rng = Random(seed)
    keys = list(modes)
    for _ in range(30 if holdout else 11):
        rng.shuffle(keys)
        for name in keys:
            args = modes[name]
            start = now()
            y = block.run(x,arena,args)
            forward[name].append(now()-start)
            del y
    return dict(shape=list(vars(shape).values()),seed=seed,digest=digest.hexdigest(),
                pack_ns=pack,forward=forward,pre=before,post=errors())


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("requires assertions")
    print("torch",torch.__version__,"numpy",np.__version__)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    device = Device("graph/native.so")
    path = Path("graph")
    with torch.inference_mode():
        start = now()
        records = []
        for j,spec in enumerate(TRAIN):
            records.append(point(device,spec,31001+j,False))
            if (j+1)%7==0:
                print("calibration",j+1)
        model = dict(device.signature(),**train(records,device.tile,device.sme,device.workers))
        model["calibration_ns"] = now()-start
        for name,obj in (("model",model),("training",records)):
            (path/(name+".json")).write_text(json.dumps(obj,allow_nan=False))
        # Freeze coefficients before executing ANY test signature.
        with (path/"test.jsonl").open("x") as out:
            for j,spec in enumerate(TEST):
                for seed in (32003,32027,32051):
                    r = point(device,spec,seed,True)
                    print(json.dumps(r,allow_nan=False,separators=(",",":")),file=out,flush=True)
                print("holdout",j+1)
