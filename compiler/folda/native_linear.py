"""Opt-in lowering for one fixed-shape, frozen CPU FP32 Linear."""
import ctypes as ct
from pathlib import Path
from random import Random
from threading import Lock
from time import perf_counter_ns as now
import weakref

import torch

from .dense import calibrate


def _library(path):
    lib = ct.CDLL(str(Path(path).resolve()))
    i,p,f = ct.c_int,ct.c_void_p,ct.c_float
    lib.folda_pack.argtypes = [i]*4+[p,i]
    lib.folda_pack.restype = p
    lib.folda_free.argtypes = [p]
    lib.folda_free.restype = None
    lib.folda_execute.argtypes = [p,i,p,i,p,i,f,f]+[i]*4
    return lib


def _check(x,shape,dtype=torch.float32):
    if (x.device.type!="cpu" or x.dtype!=dtype or x.layout!=torch.strided or
            not x.is_contiguous() or tuple(x.shape)!=shape or x.is_neg() or x.requires_grad):
        raise ValueError("expected a contiguous, detached CPU tensor of the compiled shape and dtype")


class NativeLinear:
    """Snapshot the weight. Validation is empirical, not a universal error bound.

    The compiled plan owns mutable scratch and serializes concurrent invocations.
    There is no switch to another backend after a failed check.
    """
    def __init__(self,layer,pilot,validation,library,*,workers=4):
        if (type(layer) is not torch.nn.Linear or layer.training or pilot.ndim!=2
                or not 1<=workers<=64 or layer._forward_hooks or layer._forward_pre_hooks):
            raise ValueError("requires an unmodified inference Linear and a 2D input")
        m,k = pilot.shape
        n = layer.out_features
        if not 1<=min(m,k,n) or max(m,k,n)>2**31-1 or k!=layer.in_features:
            raise ValueError("unsupported shape")
        self.shape = (m,k)
        self.n = n
        weight = layer.weight.detach()
        _check(weight,(n,k))
        _check(pilot,self.shape)
        _check(validation,self.shape)
        self.bias = None
        if layer.bias is not None:
            _check(layer.bias.detach(),(n,))
            self.bias = layer.bias.detach().clone()
        self._lib = lib = _library(library)
        self._lock = Lock()
        lanes = lib.folda_sme_lanes()
        w = max(8,2*lanes)
        start = now()
        self._plan = lib.folda_pack(m,n,k,1,weight.data_ptr(),k)
        if not self._plan:
            raise RuntimeError("cannot pack weights")
        self._finalize = weakref.finalize(self,lib.folda_free,self._plan)
        pack_ns = now()-start
        rng = Random(17629)
        def measure(plans):
            samples = {key:[] for key in plans}
            keys = list(plans)
            for _ in range(4):
                rng.shuffle(keys)
                for key in keys:
                    start = now()
                    self._run(pilot,plans[key])
                    samples[key].append(now()-start)
            return samples
        start = now()
        name,plans,raw = calibrate((m+w-1)//w,(n+w-1)//w,workers,bool(lanes),measure)
        self._schedule = plans[name]
        self.stats = dict(selected=name,pack_ns=pack_ns,search_ns=now()-start,pilot_ns=raw)
        # These are the only library references. They are outside inference.
        y = self(validation)
        for dtype,key in ((torch.float32,"fp32"),(torch.float64,"fp64")):
            b = self.bias.to(dtype) if self.bias is not None else None
            ref = torch.nn.functional.linear(validation.to(dtype),weight.to(dtype),b)
            error = (y-ref).abs().max().item()
            if not 0<=error<1e-4:
                raise ArithmeticError(key,error)
            self.stats[key] = error

    def _run(self,x,plan):
        m,k = self.shape
        y = x.new_empty((m,self.n))
        status = self._lib.folda_execute(self._plan,0,x.data_ptr(),k,y.data_ptr(),self.n,1.,0.,*plan)
        if status:
            raise RuntimeError("native GEMM failed",status)
        if self.bias is not None:
            y.add_(self.bias)
        return y

    def __call__(self,x):
        _check(x,self.shape)
        with self._lock:
            return self._run(x,self._schedule)
