"""Compare the same graph with four different implementations of its affine mean."""
import copy
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import random
import sys
from time import perf_counter_ns

import torch
from torch._inductor import config
from folda.consumer import discover, replace
from folda.torch_cpu import compile_region
import task

assert hashlib.sha256(Path(task.__file__).read_bytes()).hexdigest() == (
    "0a777c0d54e91a3a20d5cc2781e1678b90e4fcda8ed2c1f5e33009e010792b03")
torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))
torch.set_num_interop_threads(1)
config.freezing=True
lib=ct.CDLL(str(Path("bridge.so").resolve()))
for name,ni,np in (("original",3,3), ("converted",2,5), ("compress",2,4), ("dot",2,3)):
    f=getattr(lib,name)
    f.argtypes=[ct.c_int]*ni+[ct.c_void_p]*np
    f.restype=None
if sys.platform=="darwin":
    blas="Accelerate"
else:
    lib.openblas_get_config.restype=ct.c_char_p
    lib.openblas_get_corename.restype=ct.c_char_p
    blas=lib.openblas_get_config().decode()
    assert "0.3.34" in blas and "USE64BITINT" not in blas


def compiled(code_id,code,signature):
    assert code.strip()=='#include "folda/contract.h"'
    return lib


def timed(fn):
    t=perf_counter_ns()
    y=fn()
    return y,perf_counter_ns()-t


def validate(y,truth,ref):
    assert y.shape==ref.shape==truth.shape and y.dtype==torch.float32 and y.isfinite().all()
    a=(y.double()-truth).abs().max().item()
    b=(y-ref).abs().max().item()
    return dict(fp64=a,fp32=b,passed=max(a,b)<1e-4)


@torch.inference_mode()
def run(seed):
    torch.manual_seed(seed+51000)
    model=task.Model(*task.get_init_inputs()).eval()
    x,=task.get_inputs()
    graph=torch.fx.symbolic_trace(model)
    reg=discover(graph)
    assert reg.reduction=="mean" and reg.terms[0][0]=="-" and len(reg.terms)==1
    opt,kernel,_=compile_region(graph,reg,compiled,"contract")
    _,prepare=timed(kernel.prepare)
    p=kernel.prepared
    weight,bias=reg.weight,reg.bias
    n,k=weight.shape

    class Original(torch.nn.Module):
        def forward(self,a):
            assert a.is_contiguous()
            y=torch.empty(a.size(0),n)
            lib.original(a.size(0),n,k,a.data_ptr(),weight.data_ptr(),y.data_ptr())
            return y.add_(bias)

    class Converted(torch.nn.Module):
        def forward(self,a):
            assert a.is_contiguous()
            tmp=torch.empty_like(a,dtype=torch.double)
            z=torch.empty(a.size(0),dtype=torch.double)
            y=torch.empty(a.size(0),1)
            lib.converted(a.size(0),k,*(v.data_ptr() for v in (a,p,y,tmp,z)))
            return y

    full=copy.copy(model)
    full._modules=model._modules.copy()
    setattr(full,reg.start.target,Original())
    converted=replace(graph,reg,Converted())
    t=perf_counter_ns()
    ind=torch.compile(model,backend="inductor",dynamic=False,fullgraph=True)
    info=dict(seed=seed,pid=os.getpid(),threads=torch.get_num_threads(),cpu=sorted(os.sched_getaffinity(0)),
              torch_version=torch.__version__,blas=blas,blas_core=lib.openblas_get_corename().decode(),
              blas_threads=lib.openblas_get_num_threads(),torch_build=torch.__config__.show(),
              graph=str(graph.graph),optimized=str(opt.graph),prepare_ns=prepare,tests=[])
    info["inductor_wrap_ns"]=perf_counter_ns()-t
    rng=random.Random(seed)
    # The first workload is the unmodified benchmark. The second is a latency boundary case.
    for m in (x.shape[0],1):
        a=x if m==x.size(0) else torch.rand(m,k)
        funcs=dict(openblas=lambda:full(a),folda=lambda:opt(a),converted=lambda:converted(a))
        if m==x.size(0):
            funcs["inductor"]=lambda:ind(a)
        ref=model(a)
        truth=copy.deepcopy(model).double()(a.double())
        test=dict(m=m,k=k,n=n,first_ns={},errors={},rounds=[])
        names=list(funcs)
        rng.shuffle(names)
        for name in names:
            y,test["first_ns"][name]=timed(funcs[name])
            test["errors"][name]=validate(y,truth,ref)
            print(seed,m,name,test["errors"][name],flush=True)
        for _ in range(8):
            rng.shuffle(names)
            test["rounds"].append({name:timed(funcs[name])[1] for name in names})
        info["tests"].append(test)
        Path(f"run-{seed}.json").write_text(json.dumps(info,indent=2)+"\n")


if __name__=="__main__":
    run(int(sys.argv[1]))
