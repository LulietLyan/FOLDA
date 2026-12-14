"""Sparse operator experiment. Synthetic data and explicit pattern selection."""
import ctypes as ct
from pathlib import Path
import json
import os
import random
import sys
import time
import traceback
import torch
import scorch
from csr_control import CSRMean

lib=ct.CDLL(str(Path("bridge.so").resolve()))
lib.dot.argtypes=[ct.c_int]*2+[ct.c_void_p]*3
lib.dot.restype=None
threads=int(os.environ["OMP_NUM_THREADS"])
scorch.set_num_threads(threads)
torch.set_num_threads(threads)
torch.set_num_interop_threads(1)


def timed(fn):
    start=time.perf_counter_ns()
    y=fn()
    return y,time.perf_counter_ns()-start


def tensor(t):
    return t if isinstance(t,torch.Tensor) else t.to_torch()


@torch.inference_mode()
def run(seed):
    rng=random.Random(seed)
    torch.manual_seed(seed)
    n=k=2048
    record=dict(seed=seed,pid=os.getpid(),torch=torch.__version__,threads=threads,tests=[])
    shapes=[(m,d) for m in (1,256) for d in (.001,.01,.1)]
    rng.shuffle(shapes)
    for m,density in shapes:
        w=torch.randn(n,k)*(torch.rand(n,k)<density)
        x=torch.rand(m,k)
        csr=w.to_sparse_csr()
        t=dict(m=m,k=k,n=n,density=density,nnz=csr._nnz(),errors={},first_ns={},rounds=[])
        packed,t["folda_prep_ns"]=timed(lambda:CSRMean(csr,lib))
        sw,t["scorch_prep_ns"]=timed(lambda:scorch.from_torch(csr,"W"))
        truth=(x.double()@w.double().T).mean(1)
        ref=(x@w.T).mean(1)
        # Compare fused index notation and two-stage projection. The transpose
        # belongs to each implementation; no input layout is cached.
        funcs=dict(folda=lambda:packed(x),
                   einsum=lambda:tensor(scorch.einsum("nk,mk->m",sw,x,format="d"))/n,
                   staged=lambda:tensor(scorch.einsum("nk,km->nm",sw,x.T.contiguous(),format="dd")).mean(0),
                   matmul=lambda:tensor(scorch.matmul(csr,x.T.contiguous())).mean(0),
                   factored=lambda:x.double().mv(packed.p[:-1]).float())
        order=list(funcs)
        rng.shuffle(order)
        for name in order[:]:
            try:
                y,t["first_ns"][name]=timed(funcs[name])
                assert y.shape==truth.shape and y.dtype==torch.float32 and torch.isfinite(y).all()
                err=max((y-ref).abs().max().item(),(y.double()-truth).abs().max().item())
                t["errors"][name]=err
                if err>=1e-4:
                    order.remove(name)
            except Exception as exc:
                traceback.print_exc()
                t["errors"][name]=repr(exc)[:300]
                order.remove(name)
        for _ in range(8):
            rng.shuffle(order)
            t["rounds"].append({name:timed(funcs[name])[1] for name in order})
        print(seed,m,density,t["errors"],flush=True)
        record["tests"].append(t)
        Path(f"run-{seed}.json").write_text(json.dumps(record,indent=2)+"\n")


if __name__=="__main__":
    run(int(sys.argv[1]))
