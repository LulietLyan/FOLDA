"""End-to-end attention for one group of heads sharing the same KV matrices."""
import ctypes as ct
import json
import math
import os
from pathlib import Path
import random
import sys
from time import perf_counter_ns as now

import torch
from folda.placement import place
from folda.intervals import cover, schedule, visible, live_cover, peak, pipeline_cover

torch.set_num_threads(4)
torch.set_num_interop_threads(1)
lib = ct.CDLL(str(Path("bridge.dylib").resolve()))
lib.run.restype = None
lib.run.argtypes = [ct.c_int]*7+[ct.c_void_p]*9
lib.placed.restype = None
lib.placed.argtypes = [ct.c_int]*9+[ct.c_void_p]*10
OPS = ["score","softmax","join","value"]
# query tokens, heads per KV group, KV length, head dimension, window
SCREEN = [(1,4,4096,128,0), (128,4,4096,128,0), (1024,4,1024,64,0),
          (4096,4,4096,128,0), (2048,4,4096,64,512)]
VERIFY = [(1,8,8192,128,0), (16,4,8192,128,0), (192,8,8192,128,0),
          (4096,4,4096,64,0), (8192,2,8192,128,0), (16384,1,16384,64,0),
          (4096,4,8192,128,1024)]


# First two repeat diagnostic shapes. Last four are held out.
FLOW = [(192,8,8192,128,0), (4096,4,8192,128,1024),
        (512,4,8192,128,0), (2048,8,4096,128,1024),
        (6144,2,6144,128,0), (3072,4,3072,64,0)]


PILOT = [(128,4,4096,128,0), (3072,4,3072,64,0), (4096,4,8192,128,1024),
         (8192,2,8192,128,0), (16384,1,16384,64,0)]
HOLDOUT = [(1,4,8192,128,0), (13,4,4096,64,0), (4096,2,4096,64,0),
           (512,8,16384,64,0), (2048,2,4096,128,1536), (8192,1,8192,64,0),
           (12288,1,12288,128,0), (16384,2,16384,64,0)]


ABLATE = [HOLDOUT[i] for i in (2,3,4,5,7)]


class Native:
    fn = lib.run
    def __init__(self, q, k, v, spans, sme, block, pipe, workers, cap=None, cost=0):
        start = now()
        if cap == "flow":
            budget = max(t.area for t in cover(spans,len(k),block))
            tiles = pipeline_cover(spans,len(k),q.size(1),block,budget,cost)
        elif cap == "joint":
            budget = max(t.area for t in cover(spans,len(k),block))
            tiles = live_cover(spans,len(k),block,budget,cost)
        else:
            tiles = cover(spans, len(k), block, cap, cost)
        events = [(OPS.index(op),i,slot) for op,i,slot in schedule(tiles, pipe)]
        rows,d = q.shape
        s = len(k)
        slots = 1+max(e[2] for e in events)
        extent = max(t.area for t in tiles)
        if pipe:
            extent = peak(tiles)
        tmp = max(((t.rows+15)//16*16)*max(d,t.hi-t.lo) for t in tiles)
        size = (2*s*d+tmp if sme else 0)+extent+workers*s+rows
        assert size < 2**31 and s*d < 2**31 and rows*d < 2**31
        plans = [spans, [list(vars(t).values()) for t in tiles], events]
        self.tables = [torch.tensor(p, dtype=torch.int32) for p in plans]
        self.meta = dict(sme=sme, workers=workers, slots=slots, score_bytes=extent*4, work_bytes=size*4,
                         cells=sum(t.area for t in tiles), tiles=plans[1], events=events,
                         plan_ns=now()-start)
        self.buf = torch.full((size+32,), float("nan"))
        self.out = torch.full((rows+1,d), float("nan"))
        self.inputs = (q,k,v)
        self.args = (int(sme),s,d,workers,len(events),extent,tmp,
                     *(x.data_ptr() for x in self.tables+[q,k,v,self.out,self.buf]))

    def __call__(self):
        self.fn(*self.args, None)
        return self.out[:-1]

    def profile(self):
        times = torch.zeros(5, dtype=torch.int64)
        self.fn(*self.args, times.data_ptr())
        assert self.buf[-32:].isnan().all() and self.out[-1].isnan().all()
        return times.tolist()


class Placed(Native):
    fn = lib.placed

    def __init__(self,q,k,v,spans,block=128,stripe=0,producer=False,early=False,limit=0,queued=False,storage=0):
        start = now()
        rows,d = q.shape
        s,workers = len(k),3
        tiles = cover(spans,s,block)
        ops,slots = place(tiles,stripe,producer,early,limit)
        events = [(OPS.index(op),i,r,m) for op,i,r,m in ops]
        cap = max(t.area for t in tiles)
        tmp = 0 if producer else max(((m+15)//16*16)*(tiles[i].hi-tiles[i].lo)
                                     for op,i,_,m in ops if op=="value")
        assert storage in (0,1,2) and not (storage and producer)
        if storage:
            tmp = cap
        buffers = (3 if producer else 2)*cap
        size = 2*s*d+buffers+tmp+workers*s+rows
        assert size<2**31 and s*d<2**31 and rows*d<2**31
        plans = [spans,[list(vars(t).values()) for t in tiles],events,slots]
        self.tables = [torch.tensor(p,dtype=torch.int32) for p in plans]
        self.meta = dict(sme=True, workers=workers, storage=storage,limit=limit,queued=queued,stripe=stripe, producer=producer, early=early,
                         slots=slots, score_bytes=4*buffers, work_bytes=4*size, pack_bytes=tmp*4,
                         cells=sum(t.area for t in tiles),tiles=plans[1],events=events,plan_ns=now()-start)
        self.buf = torch.full((size+32,),float("nan"))
        self.storage = torch.full((((rows+15)//16*16)+1,d),float("nan"))
        self.out = self.storage[:rows+1]
        self.inputs = (q,k,v)
        self.args = (s,d,workers,len(events),cap,tmp,int(producer),1 if early else (2 if queued else 0),storage,
                     *(x.data_ptr() for x in self.tables+[q,k,v,self.storage,self.buf]))

    def profile(self):
        self.out = self.storage
        try:
            return super().profile()
        finally:
            self.out = self.storage[:self.inputs[0].size(0)+1]


def reference(q,k,v,spans):
    pos = torch.arange(len(k))[None,:]
    bounds = torch.tensor(spans)
    kd,vd = k.double().T,v.double()
    out = []
    for i in range(0,len(q),128):
        lo,hi = bounds[i:i+128].T
        score = (q[i:i+128].double() @ kd)/math.sqrt(q.size(1))
        score.masked_fill_((pos<lo[:,None]) | (pos>=hi[:,None]), -math.inf)
        out.append(score.softmax(1) @ vd)
    return torch.cat(out)


def methods(q,k,v,spans,phase):
    specs = dict(acc=(False,256,False,4), fixed=(True,256,False,4),
                 sync3=(True,256,False,3), pipe=(True,256,True,3),
                 short=(True,64,True,3), bounded=(True,256,True,3,262144,8192),
                 bounded_sync=(True,256,False,3,262144,8192))
    if phase in ("verify","flow"):
        # Equal peak score budget as the fixed sequential plan.
        for name in ("short","bounded","bounded_sync"):
            del specs[name]
        specs.update(half=(True,128,True,3), joint=(True,256,True,3,"joint",65536),
                     joint_sync=(True,256,False,3,"joint",65536),
                     acc_pipe=(False,256,True,3))
    if phase == "flow":
        del specs["joint_sync"]
        specs.update(flow=(True,256,True,3,"flow",65536),
                     flow_sync=(True,256,False,3,"flow",65536))
    if phase=="ablate":
        controls = dict(whole={},staged=dict(stripe=16,storage=2),distinct=dict(stripe=16,storage=1),
                        recycle=dict(stripe=16),stream=dict(limit=1<<20))
        return {n:Placed(q,k,v,spans,early=True,**spec) for n,spec in controls.items()}
    if phase in ("pilot","holdout"):
        controls = dict(half=(True,128,True,3),pipe=(True,256,True,3),
                        acc_pipe=(False,256,True,3),acc_half=(False,128,True,3))
        funcs = {n:Native(q,k,v,spans,*spec) for n,spec in controls.items()}
        variants = dict(whole={},s16=dict(stripe=16),s32=dict(stripe=32),
                        s64=dict(stripe=64),producer=dict(producer=True),early=dict(early=True))
        if phase == "holdout":
            variants = dict(whole={},queued=dict(queued=True),early=dict(early=True),
                            cap=dict(limit=1<<20),stream=dict(early=True,limit=1<<20),
                            s16=dict(stripe=16))
        funcs.update({name:Placed(q,k,v,spans,**opts) for name,opts in variants.items()})
        return funcs
    return {name:Native(q,k,v,spans,*spec) for name,spec in specs.items()}


def test(shape,seed,phase):
    tokens,g,s,d,w = shape
    torch.manual_seed(seed+tokens*1000+s)
    rng = random.Random(seed+tokens+s)
    q,k,v = [torch.randn(m,d) for m in (tokens*g,s,s)]
    spans = visible(tokens,g,s,w)
    truth = reference(q,k,v,spans)
    a = q.view(tokens,g,d).transpose(0,1)
    b,c = (x.expand(g,-1,-1) for x in (k,v))
    causal = tokens == s and not w
    mask = None
    if not causal and (tokens>1 or w):
        end = torch.arange(s-tokens+1,s+1)[:,None]
        mask = torch.arange(s)[None,:] < end
        if w:
            mask &= torch.arange(s)[None,:] >= end-w
    def torch_sdpa():
        y = torch.nn.functional.scaled_dot_product_attention(a,b,c,attn_mask=mask,is_causal=causal)
        return y.transpose(0,1).contiguous().view(-1,d)
    funcs = methods(q,k,v,spans,phase)
    rec = dict(shape=shape, visible=sum(r-l for l,r in spans), first={}, error={}, rounds=[],
               plans={name:f.meta for name,f in funcs.items()})
    if phase not in ("pilot","ablate") and (phase!="holdout" or g*tokens*s<=2**27):
        funcs["torch"] = torch_sdpa
    names = list(funcs)
    rng.shuffle(names)
    for name in names:
        t = now()
        out = funcs[name]()
        rec["first"][name] = now()-t
        rec["error"][name] = (out.double()-truth).abs().max().item()
        assert out.shape == truth.shape and out.dtype == torch.float32
        assert rec["error"][name] < 1e-4, (name, rec["error"][name])
        del out
    if phase in ("holdout","ablate"):
        # Every alternative using the same SME and Softmax kernels must also
        # agree bitwise with the placement control on the very same input.
        base = funcs["whole"]().clone()
        for name in (names if phase=="ablate" else ("queued","early","cap","stream","s16")):
            assert torch.equal(funcs[name](),base),name
        rec["bitwise"] = True
    for _ in range(9 if phase in ("screen","pilot") else 15):
        rng.shuffle(names)
        times = {}
        for name in names:
            t = now()
            y = funcs[name]()
            times[name] = now()-t
            del y
        rec["rounds"].append(times)
    for name,f in funcs.items():
        if name=="torch":
            continue
        rec["plans"][name]["profile"] = [f.profile() for _ in range(3)]
        assert (f.out[:-1].double()-truth).abs().max().item() < 1e-4
    return rec


if __name__ == "__main__":
    phase,seed = sys.argv[1],int(sys.argv[2])
    shapes = dict(screen=SCREEN,verify=VERIFY,flow=FLOW,pilot=PILOT,holdout=HOLDOUT,ablate=ABLATE)[phase].copy()
    random.Random(seed).shuffle(shapes)
    result = dict(seed=seed,pid=os.getpid(),phase=phase,tests=[])
    with torch.inference_mode():
        for shape in shapes:
            print(seed,shape,flush=True)
            result["tests"].append(test(shape,seed,phase))
            Path(f"raw/{seed}.json").write_text(json.dumps(result)+"\n")
