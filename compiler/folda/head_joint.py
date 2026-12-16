"""Opt-in joint lowering of a tuple of frozen parallel Linear heads."""
import ctypes as ct
from dataclasses import dataclass
from random import Random
from statistics import median
from threading import Lock
from pathlib import Path
import os
from time import perf_counter_ns as now
import weakref

import torch
from torch import fx,nn

from .head_space import certificate,alternatives
from .head_cost import schedules,policies,tile_frontier
from .native_linear import _library,_check
from .readout_tuning import validate_graph


def extract(gm):
    """All uses of the only input must be plain Linear calls returned once."""
    if (not isinstance(gm,fx.GraphModule) or torch.is_grad_enabled() or
            any(m.training or m._forward_hooks or m._forward_pre_hooks for m in gm.modules())):
        raise ValueError("expected a frozen, hook-free FX graph in inference mode")
    nodes = list(gm.graph.nodes)
    x,out = nodes[0],nodes[-1]
    heads = out.args[0] if out.op=="output" else None
    if (x.op!="placeholder" or not isinstance(heads,tuple) or not 2<=len(heads)<=8
            or any(not isinstance(h,fx.Node) for h in heads)
            or len(heads)!=len(nodes)-2 or set(heads)!=set(nodes[1:-1])):
        raise ValueError("expected tuple of sibling projections")
    weights,bias = [],[]
    for h in heads:
        if h.op!="call_module" or h.args!=(x,) or h.kwargs:
            raise ValueError("unsupported head")
        layer = gm.get_submodule(h.target)
        if type(layer) is not nn.Linear or "forward" in vars(layer):
            raise ValueError("expected a Linear")
        shape = weights[0].shape if weights else (layer.out_features,layer.in_features)
        w = layer.weight.detach()
        b = w.new_zeros(shape[0]) if layer.bias is None else layer.bias.detach()
        _check(w,tuple(shape))
        _check(b,(shape[0],))
        weights.append(w)
        bias.append(b)
    w,b = torch.stack(weights),torch.stack(bias)
    if min(w.shape)<=0 or not torch.isfinite(w).all() or not torch.isfinite(b).all():
        raise ValueError("invalid parameters")
    return w,b


@dataclass
class Program:
    block: object
    schedule: tuple

    def __call__(self,x):
        return self.block.run(x,self.schedule)


class Block:
    """One weight layout shared by all physical schedules for this width."""
    def __init__(self,lib,m,w,b,plan):
        self.q,self.d,self.k = w.shape
        self.n = self.d*plan.width
        self.m,self.lib,self.bias = m,lib,b
        encoded = torch.cat([w[i] for i in plan.selected],dim=0)
        self.decoder = torch.tensor([[float(c) for c in row] for row in plan.decoder],
                                    dtype=torch.double,device="cpu")
        self.ptr = lib.folda_pack(m,self.n,self.k,1,encoded.data_ptr(),self.k)
        if not self.ptr:
            raise RuntimeError("cannot pack projected heads")
        self._finalize = weakref.finalize(self,lib.folda_free,self.ptr)
        self.scratch = w.new_empty((m,self.n))
        self.lock = Lock()

    def run(self,x,schedule):
        _check(x,(self.m,self.k))
        y = x.new_empty((self.q,self.m,self.d))
        with self.lock:
            status = self.lib.folda_heads(self.ptr,x.data_ptr(),self.scratch.data_ptr(),y.data_ptr(),
                                          self.q,self.d,self.decoder.data_ptr(),self.bias.data_ptr(),
                                          *schedule)
        if status:
            raise RuntimeError("native heads failed",status)
        return y.unbind(0)


class HeadCache:
    """Process-local rankings for one user-defined execution environment.

    Recreate after a CPU pool, load or frequency policy change. Never keeps a
    weight, decoder, pointer, activation, gate decision or measured test time.
    """
    def __init__(self):
        self._order = {}
        self._lock = Lock()

    def get(self,key):
        with self._lock:
            return self._order.get(key)

    def remember(self,key,order):
        with self._lock:
            self._order[key] = tuple(order)


class HeadSearch:
    def __init__(self,gm,pilot,library,workers=4,*,lazy=False,frontier=False):
        if type(workers)!=int or not 1<=workers<=64 or pilot.ndim!=2:
            raise ValueError("worker budget or input dimensions")
        start = now()
        w,b = extract(gm)
        m,k = pilot.shape
        q,d,depth = w.shape
        if min(m,k)<1 or k!=depth or max(m,k,q*d)>2**31-1:
            raise ValueError("incompatible or empty input")
        _check(pilot,(m,k))
        analyzed = now()
        try:
            space = certificate(w.numpy())
        except ArithmeticError:
            space = None
        plans = list(alternatives(q,space))
        factored = now()
        lib = _library(library)
        i,p = ct.c_int,ct.c_void_p
        lib.folda_heads.argtypes = [p]*4+[i,i,p,p]+[i]*4
        lanes = lib.folda_sme_lanes()
        tile = max(8,2*lanes)
        if frontier and not any(not any(row) for row in plans[0].decoder):
            keep = tile_frontier((plan.width for plan in plans),d,tile)
            plans = [plan for plan in plans if plan.width in keep]
        self.q = q
        self.programs = {}
        self._source = lib,m,w,b
        self._layouts = {plan.width:plan for plan in plans}
        self.meta = dict(shape=[m,k,q,d],rank=None if space is None else space.width,
                         minimum_tested=plans[0].width,frontier=frontier,
                         tile=tile,workers=workers,analysis_ns=analyzed-start,
                         factor_ns=factored-analyzed,layouts={},schedules={})
        for plan in plans:
            n = plan.width*d
            rows = ((m+tile-1)//tile)*tile
            cols = ((n+tile-1)//tile)*tile
            self.meta["layouts"][str(plan.width)] = dict(
                selected=plan.selected,pack_ns=None,columns=cols,
                bytes=4*((rows+cols)*k+m*n+q*d)+8*q*plan.width,
                terms=[sum(bool(v) for v in row) for row in plan.decoder])
            for mode,args in schedules(m,n,tile,bool(lanes),workers).items():
                key = f"{plan.width}.{mode}"
                self.meta["schedules"][key] = args
        if not lazy:
            self.materialize()
        self.meta["prepare_ns"] = now()-start

    def signature(self,library):
        # Use exact decoder tuples. Matching rank alone does not imply the same
        # reconstruction or direct-store fast paths.
        path = Path(library).resolve()
        st = path.stat()
        affinity = tuple(sorted(os.sched_getaffinity(0))) if hasattr(os,"sched_getaffinity") else ()
        return (str(path),st.st_mtime_ns,st.st_size,affinity,torch.get_num_threads(),
                tuple(self.meta["shape"]),self.meta["tile"],tuple(self._layouts.values()),
                tuple(self.meta["schedules"].items()))

    def materialize(self,key=None):
        for width,plan in self._layouts.items():
            if key is not None and int(key.split(".")[0])!=width:
                continue
            info = self.meta["layouts"][str(width)]
            if info["pack_ns"] is not None:
                continue
            start = now()
            block = Block(*self._source,plan)
            info["pack_ns"] = now()-start
            for name,schedule in self.meta["schedules"].items():
                if int(name.split(".")[0])==width:
                    self.programs[name] = Program(block,schedule)
        if key is not None:
            return self.programs[key]

    def tune(self,pilot,seed=17641,rounds=7):
        if rounds<3:
            raise ValueError("expected warm-up and at least two trials")
        self.materialize()
        start = now()
        order = list(self.programs)
        rng = Random(seed)
        samples = {a:[] for a in order}
        for _ in range(rounds+1):
            rng.shuffle(order)
            for a in order:
                fn = self.programs[a]
                t = now()
                output = fn(pilot)
                samples[a].append(now()-t)
                del output
        self.meta.update(pilot=samples,tune_ns=now()-start)
        self.meta["choices"] = policies(samples,self.programs,self.q)
        return self.meta["choices"]


def compile_heads(gm,pilot,validation,library,*,workers=4,cache=None,frontier=False):
    """Reuse order only. Rebuild a fresh numerical certificate on every call.

    Pattern mismatches raise ValueError. Rejected candidates are recorded.
    If no candidate meets the gate return the original graph explicitly.
    With frontier=True the rank control in choices denotes the narrowest
    tested layout, which may exceed the certified rank.
    """
    begin = now()
    search = HeadSearch(gm,pilot,library,workers,lazy=True,frontier=frontier)
    signature = search.signature(library) if cache is not None else None
    order = cache.get(signature) if cache is not None else None
    hit = order is not None
    if not hit:
        search.materialize()
        search.tune(pilot)
        samples = search.meta["pilot"]
        order = tuple(sorted(samples,key=lambda a:median(samples[a][1:])))
        if cache is not None:
            cache.remember(signature,order)
    rejected = {}
    validation_ns = 0
    for key in order:
        program = search.materialize(key)
        start = now()
        fn,gate = validate_graph(program,gm,validation,{})
        validation_ns += now()-start
        if gate["status"]=="validated":
            break
        rejected[key] = [gate["fp32"],gate["fp64"]]
    else:
        fn,key,gate = gm,None,dict(status="rejected")
    info = dict(search.meta,**gate,selected=key,rejected=rejected,cache_hit=hit,
                validation_ns=validation_ns,compile_ns=now()-begin)
    return fn,info
