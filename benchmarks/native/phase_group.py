"""Replay one captured Qwen3 GQA group via the very same libllama symbols."""
import ctypes as ct
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter_ns

import numpy as np
from phase_build import barriers,ROOT


def run(test,lib,*,pricing=False):
    n = test["shape"][0]
    inputs = ROOT/"experiments/pipeline/inputs"
    q,k,v,y = [np.fromfile(inputs/f"{n}-0-{name}.bin","f").reshape(-1,128) for name in "qkvy"]
    assert q.shape==y.shape==(4*n,128) and k.shape==v.shape==(n,128)
    ranges = np.zeros((4*n,2),dtype="i")
    ranges[:,1] = np.arange(4*n)//4+1
    refs = [y]
    for tp in ("f","d"):
        z = np.einsum("ik,jk->ij",q.astype(tp),k.astype(tp),optimize=False)/np.dtype(tp).type(128**.5)
        assert np.isfinite(z).all()
        z[np.arange(n)[None,:]>=ranges[:,1:]] = -np.inf
        z = np.exp(z-z.max(1,keepdims=True))
        refs.append(np.einsum("ij,jk->ik",z/z.sum(1,keepdims=True),v.astype(tp),optimize=False))
        assert np.isfinite(refs[-1]).all() and np.max(np.abs(refs[-1]-y))<1.e-4
    out = np.empty_like(y)
    space = np.empty(max(p["extent"] for p in test["plans"].values())//4,"f")
    scales = np.empty(4*n,"f")
    pointers = [x.ctypes.data for x in (ranges,q,k,v,out,space,scales)]
    I,P = ct.c_int,ct.c_void_p
    workers,keep,methods = [],[],{}
    for backend in (("native",) if pricing else ("library","scalar","native")):
        create = getattr(lib,f"audit_{backend}_create_queue")
        destroy = getattr(lib,f"audit_{backend}_destroy_queue")
        forward = getattr(lib,f"audit_{backend}_attention")
        create.argtypes,create.restype = [I],P
        destroy.argtypes,destroy.restype = [P],None
        forward.argtypes = [P]+[I]*4+[P]*9
        queue = create(8)
        workers.append((destroy,queue))
        for mode in (("joint","wave","sync128") if pricing else ("joint","blocked","serial","sync128")):
            plan = test["plans"]["joint" if mode in ("serial","blocked") else mode]
            events = barriers(plan["steps"]) if mode=="blocked" else plan["steps"]
            steps,tiles = np.array(events,"i"),np.array(plan["tiles"],"i")
            keep.extend((steps,tiles))
            args = (queue if mode in ("joint","blocked","wave") else None,1,0,128,len(steps),
                    steps.ctypes.data,tiles.ctypes.data,*pointers)
            methods[backend+"."+mode] = lambda f=forward,a=args:f(*a)

    def verify():
        result = {}
        for name,fn in methods.items():
            out.fill(np.nan)
            assert fn()>=0
            result[name] = [float(np.max(np.abs(out-r))) for r in refs]
        return result

    if not pricing:
        assert lib.audit_library_set_blas_mode(1)==1
    pre = verify()
    raw = []
    for seed in ((50207,50221,50227) if pricing else (48109,48121,48131,48157,48163)):
        rng = Random(seed)
        times = {k:[] for k in methods}
        keys = list(methods)
        for _ in range(30):
            rng.shuffle(keys)
            for key in keys:
                fn = methods[key]
                start = perf_counter_ns()
                status = fn()
                times[key].append(perf_counter_ns()-start)
                assert status>=0
        raw.append(dict(seed=seed,times=times))
    post = verify()
    for destroy,queue in workers:
        destroy(queue)
    h = sha256()
    for a in (q,k,v):
        h.update(a)
    return dict(n=n,digest=h.hexdigest(),pre=pre,post=post,raw=raw)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("requires assertions")
    lib = ct.CDLL(str(ROOT/"build/bin/libllama.dylib"))
    tests = json.loads((ROOT/"benchmarks/native/schedules.json").read_text())["tests"]
    results = [run(test,lib) for test in tests if len(test["shape"])==5]
    with (ROOT/"audit/group.json").open("x") as f:
        json.dump(results,f,allow_nan=False,separators=(",",":"))
