"""Sequential execution of frozen head groups using one graph-owned arena."""
import ctypes as ct
from hashlib import sha256
import os
from pathlib import Path
import weakref

import torch

from .graph_cost import Shape
from .native_linear import _library,_check


def describe(m,k,d,layout):
    taps = slow = 0
    for row in layout.decoder:
        terms = [x for x in row if x]
        if terms!=[1]:
            taps += len(terms)
            slow += 1
    return Shape(m,k,len(layout.decoder),d,layout.width,taps,slow)


class Device:
    def __init__(self,path,workers=4):
        if type(workers)!=int or not 1<=workers<=64:
            raise ValueError("invalid worker budget")
        self.lib = lib = _library(path)
        p,i = ct.c_void_p,ct.c_int
        lib.folda_bank.argtypes = [i,i,i,p]
        lib.folda_bank.restype = p
        lib.folda_arena.argtypes = [p,p,p,ct.c_longlong,p,i,i,p,p,i,i,i,i]
        lib.folda_arena.restype = i
        lanes = lib.folda_sme_lanes()
        self.tile = max(8,2*lanes)
        self.workers = workers
        self.sme = bool(lanes)
        self.digest = sha256(Path(path).read_bytes()).hexdigest()
        self.check()

    def check(self):
        lanes = self.lib.folda_sme_lanes()
        if self.tile!=max(8,2*lanes) or self.sme!=bool(lanes):
            raise RuntimeError("streaming length changed")
        if hasattr(os,"sched_getaffinity") and len(os.sched_getaffinity(0))<self.workers:
            raise RuntimeError("insufficient allocated cores")

    def signature(self):
        return dict(tile=self.tile,sme=self.sme,workers=self.workers,binary=self.digest)


class Bank:
    def __init__(self,device,m,weights,bias,ids,plan):
        if (weights.ndim!=3 or len(ids)!=len(plan.decoder) or
                any(len(row)!=plan.width for row in plan.decoder) or
                any(not 0<=i<len(weights) for i in ids) or
                any(not 0<=i<len(ids) for i in plan.selected) or
                max(m,*weights.shape,weights.shape[1]*len(ids))>=2**31):
            raise ValueError("invalid bank shape or decoder")
        _check(weights,tuple(weights.shape))
        _check(bias,tuple(weights.shape[:2]))
        self.lib = device.lib
        self.tile = device.tile
        self.shape = s = describe(m,weights.shape[2],weights.shape[1],plan)
        encoded = torch.cat([weights[ids[j]] for j in plan.selected],dim=0)
        self.bias = torch.stack([bias[i] for i in ids])
        self.decoder = torch.tensor([[float(a) for a in row] for row in plan.decoder],
                                    dtype=torch.float64,device="cpu")
        self.ptr = self.lib.folda_bank(m,s.n,s.k,encoded.data_ptr())
        if not self.ptr:
            raise RuntimeError("native bank allocation failed")
        self._finalize = weakref.finalize(self,self.lib.folda_free,self.ptr)

    def run(self,x,arena,args):
        s = self.shape
        _check(x,(s.m,s.k))
        _check(arena,(arena.numel(),))
        y = x.new_empty((s.q,s.m,s.d))
        status = self.lib.folda_arena(self.ptr,x.data_ptr(),arena.data_ptr(),arena.numel(),y.data_ptr(),
                                      s.q,s.d,self.decoder.data_ptr(),self.bias.data_ptr(),*args)
        if status:
            raise RuntimeError("native arena call failed",status)
        return y.unbind(0)
