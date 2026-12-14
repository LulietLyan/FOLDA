"""One RMS-normalized input with three consumers. Experimental Apple M4 driver."""
import ctypes as ct
import json
import math
import os
from pathlib import Path
import random
import sys
from time import perf_counter_ns as now

import torch
from folda.lifetime import Event, assign

torch.set_num_threads(4)
torch.set_num_interop_threads(1)
lib=ct.CDLL(str(Path("bridge.dylib").resolve()))
lib.forward.restype=None
lib.forward.argtypes=[ct.c_int]*5+[ct.c_void_p]*6
SHAPES=[(256,1024,128),(512,4096,128),(256,8192,64),(128,16384,64),
        (128,16384,256),(512,16384,64)]
NAMES=["whole","distinct","reuse","late","barrier","accelerate"]


def plan(m,kind):
    block=m if kind=="whole" else 16
    if kind=="accelerate":
        return m,1,[]
    steps=[]
    for i in range(m//block):
        steps.extend([(-1,i),(0,i),(1,i)])
        if kind=="late":
            if i:
                steps.append((2,i-1))
        elif kind!="barrier":
            steps.append((2,i))
    if kind=="late":
        steps.append((2,m//block-1))
    if kind=="barrier":
        steps.extend((2,i) for i in range(m//block))
    events=[Event(creates=(i,)) if op<0 else Event(reads=(i,)) for op,i in steps]
    slots=assign(events,reuse=kind!="distinct")
    return block,1+max(slots.values()),[(op,i*block,block,slots[i]) for op,i in steps]


class Run:
    def __init__(self,name,x,g,w):
        m,k=x.shape
        n=w.numel()//(3*k)
        t=now()
        block,slots,steps=plan(m,name)
        table=torch.tensor(steps,dtype=torch.int32)
        self.meta=dict(steps=steps,slots=slots,block=block,plan_ns=now()-t)
        size=m+block*k*slots
        self.meta["bytes"]=size*4
        work=torch.full((size+32,),float("nan"))
        out=torch.full((3*m*n+32,),float("nan"))
        self.refs=[table,x,g,w,out,work]
        self.args=(m,k,n,len(steps),block,*(v.data_ptr() for v in self.refs))
        self.y=out[:-32].view(m,3,n).transpose(0,1) if name=="accelerate" else out[:-32].view(3,m,n)

    def __call__(self):
        lib.forward(*self.args)
        return self.y


def test(shape,seed):
    m,k,n=shape
    torch.manual_seed(seed+m*1000+k+n)
    x=torch.randn(m,k)
    gain=torch.rand(k)+0.5
    weights=torch.randn(k,3*n)/math.sqrt(k)
    start=now()
    packed=weights.view(k,3*n//64,64).permute(1,0,2).contiguous()
    prepare=now()-start
    xd=x.double()
    norm=xd*torch.rsqrt(xd.square().mean(1,keepdim=True)+1e-6)*gain.double()
    truth=(norm@weights.double()).reshape(m,3,n).transpose(0,1)
    runs={name:Run(name,x,gain,weights if name=="accelerate" else packed) for name in NAMES}
    rng=random.Random(seed+m+k+n)
    names=NAMES.copy()
    rng.shuffle(names)
    rec=dict(shape=shape,prepare_ns=prepare,plans={n:f.meta for n,f in runs.items()},
             first_ns={},errors={},rounds=[])
    for name in names:
        start=now()
        output=runs[name]()
        rec["first_ns"][name]=now()-start
        err=(output.double()-truth).abs().max().item()
        assert err<1e-4 and output.shape==truth.shape,(name,err)
        rec["errors"][name]=err
    for name in names:
        if name!="accelerate":
            assert torch.equal(runs[name].y,runs["whole"].y)
    for _ in range(20):
        rng.shuffle(names)
        times={}
        for name in names:
            start=now()
            runs[name]()
            times[name]=now()-start
        rec["rounds"].append(times)
    for name,f in runs.items():
        assert all(t[-32:].isnan().all() for t in f.refs[-2:])
        assert (f.y.double()-truth).abs().max().item()<1e-4
    return rec


if __name__=="__main__":
    seed=int(sys.argv[1])
    shapes=SHAPES.copy()
    random.Random(seed).shuffle(shapes)
    data=dict(seed=seed,pid=os.getpid(),tests=[])
    with torch.inference_mode():
        for shape in shapes:
            print(seed,shape,flush=True)
            data["tests"].append(test(shape,seed))
            Path(f"raw/{seed}.json").write_text(json.dumps(data)+"\n")
