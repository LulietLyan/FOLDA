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
        lib.folda_bank_f16.argtypes = [i,i,i,p]
        lib.folda_bank_f16.restype = p
        lib.folda_free_f16.argtypes = [p]
        lib.folda_free_f16.restype = None
        lib.folda_f16_workspace_bytes.argtypes = [i,i,i,i]
        lib.folda_f16_workspace_bytes.restype = ct.c_longlong
        lib.folda_arena_f16.argtypes = [p,p,p,ct.c_longlong,p,i,i,p,p,i,i,i,i]
        lib.folda_arena_f16.restype = i
        lib.folda_f16_sme.restype = i
        lib.folda_choose_schedule.argtypes = [i]*5+[ct.POINTER(i)]*4
        lib.folda_choose_schedule.restype = i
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
        self.dtype = weights.dtype
        if self.dtype not in (torch.float32, torch.float16):
            raise ValueError("bank weights must be FP32 or FP16")
        _check(weights,tuple(weights.shape),self.dtype)
        _check(bias,tuple(weights.shape[:2]),self.dtype)
        self.lib = device.lib
        self.tile = device.tile
        self.shape = s = describe(m,weights.shape[2],weights.shape[1],plan)
        encoded = torch.cat([weights[ids[j]] for j in plan.selected],dim=0).contiguous()
        self.bias = torch.stack([bias[i] for i in ids]).float().contiguous()
        self.decoder = torch.tensor([[float(a) for a in row] for row in plan.decoder],
                                    dtype=torch.float64,device="cpu")
        if self.dtype==torch.float16:
            self.ptr = self.lib.folda_bank_f16(m,s.n,s.k,encoded.data_ptr())
            release = self.lib.folda_free_f16
        else:
            self.ptr = self.lib.folda_bank(m,s.n,s.k,encoded.data_ptr())
            release = self.lib.folda_free
        if not self.ptr:
            raise RuntimeError("native bank allocation failed")
        self._encoded = encoded
        self._finalize = weakref.finalize(self,release,self.ptr)

    def run(self,x,arena,args):
        s = self.shape
        _check(x,(s.m,s.k),self.dtype)
        if self.dtype==torch.float16:
            need = self.lib.folda_f16_workspace_bytes(s.m,s.n,s.k,args[0])
            if arena.numel()*arena.element_size() < need:
                raise RuntimeError("FP16 arena is smaller than the packed workspace")
            y = x.new_empty((s.q,s.m,s.d))
            status = self.lib.folda_arena_f16(
                self.ptr,x.data_ptr(),arena.data_ptr(),arena.numel()*arena.element_size(),
                y.data_ptr(),s.q,s.d,self.decoder.data_ptr(),self.bias.data_ptr(),*args)
        else:
            _check(arena,(arena.numel(),))
            y = x.new_empty((s.q,s.m,s.d))
            status = self.lib.folda_arena(self.ptr,x.data_ptr(),arena.data_ptr(),arena.numel(),y.data_ptr(),
                                          s.q,s.d,self.decoder.data_ptr(),self.bias.data_ptr(),*args)
        if status:
            raise RuntimeError("native arena call failed",status)
        return y.unbind(0)
