"""Bind emitted native code to an FX region for static CPU inference."""
import ctypes as ct
import hashlib
import operator
import torch
from .consumer import emit, replace


def ptr(tensor):
    return None if tensor is None else tensor.data_ptr()


def compile_region(gm, region, build, backend):
    code, vectors = emit(region)
    tag = "op_"+hashlib.sha256(code.encode()).hexdigest()[:16]
    sig = dict(compress=(2,4),dot=(2,3)) if region.reduction else dict(prepare=(2,2),compute=(4,6))
    native = build(tag,code,sig)
    kernel = Projection(region,vectors,native,backend)
    return replace(gm,region,kernel), kernel, tag


class Projection(torch.nn.Module):
    def __init__(self, region, vectors, native, backend):
        super().__init__()
        self.region = region
        self.vectors = vectors
        self.vec = (ct.c_void_p*len(vectors))(*(ptr(v) for v in vectors))
        self.lib = native
        self.backend = backend
        self.n,self.k = region.weight.shape
        self.prepared = None
        w,b = region.weight,region.bias
        for tensor in [w]+([b] if b is not None else []):
            if tensor.dtype!=torch.float32 or not tensor.is_contiguous() or tensor.device.type!="cpu":
                raise ValueError("expected contiguous CPU FP32 parameters")
        if min(self.n,self.k)<=0 or self.n*self.k>=2**31:
            raise ValueError("weight exceeds native index range")
        if backend not in ("accelerate","sme","contract") or bool(region.reduction)!=(backend=="contract"):
            raise ValueError("incompatible projection backend")
        if backend=="sme" and (self.k%64 or self.n%64):
            raise ValueError("incomplete SME panels")
        if backend!="contract" and self.n%4:
            raise ValueError("incomplete NEON vector")

    def prepare(self):
        r = self.region
        n,k = self.n,self.k
        if self.backend=="contract":
            scale = torch.ones(n,dtype=torch.double)
            shift = r.bias.double() if r.bias is not None else torch.zeros_like(scale)
            for op,v in r.terms:
                if isinstance(v,torch.Tensor):
                    v=v.double()
                fn = {"+":operator.add,"-":operator.sub,"*":operator.mul,"/":operator.truediv}[op]
                shift = fn(shift,v)
                if op in ("*","/"):
                    scale = fn(scale,v)
            if r.reduction=="mean":
                scale,shift = scale/n,shift/n
            self.prepared = torch.empty(k+1,dtype=torch.double)
            self.lib.compress(n,k,ptr(r.weight),ptr(scale),ptr(shift),ptr(self.prepared))
        elif self.backend=="sme":
            self.prepared = torch.empty_like(r.weight)
            self.lib.prepare(n,k,ptr(r.weight),ptr(self.prepared))
        else:
            self.prepared = r.weight

    def forward(self,x):
        if (torch.is_grad_enabled() or x.ndim!=2 or x.shape[1]!=self.k or
            x.device.type!="cpu" or x.dtype!=torch.float32 or not x.is_contiguous()):
            raise ValueError("expected a contiguous FP32 inference matrix")
        m,k,n = x.shape[0],self.k,self.n
        if m<=0 or max(m*k,m*n)>=2**31 or self.prepared is None:
            raise ValueError("invalid projection or missing preparation")
        if self.backend=="contract":
            y = torch.empty(m,1)
            self.lib.dot(m,k,ptr(x),ptr(self.prepared),ptr(y))
        else:
            sme = self.backend=="sme"
            if sme and m%32:
                raise ValueError("incomplete SME rows")
            y = torch.empty(m,n)
            tmp = torch.empty_like(x) if sme else None
            self.lib.compute(int(sme),m,n,k,ptr(x),ptr(self.prepared),ptr(self.region.bias),
                             self.vec,ptr(y),ptr(tmp))
        return y
