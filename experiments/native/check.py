"""The harness loads the reference library separately from the native object."""
import ctypes as ct
import os
import sys
from pathlib import Path

I,P,F = ct.c_int,ct.c_void_p,ct.c_float
N = ct.CDLL("./dense/native.so")
def tasks():
    return set(map(int,os.listdir("/proc/self/task"))) if sys.platform=="linux" else set()


def pin(created):
    if sys.platform=="linux":
        ids = sorted(os.sched_getaffinity(0))
        for tid,cpu in zip(sorted(created),ids[1:]):
            os.sched_setaffinity(tid,{cpu})
            assert os.sched_getaffinity(tid)=={cpu}


before = tasks()
B = ct.CDLL("./dense/control.so")
assert B.threads(4)
pool = tasks()-before
if sys.platform=="linux":
    assert len(pool)==3,pool
    pin(pool)
    print("pinned BLAS workers",sorted(pool),sorted(os.sched_getaffinity(0))[1:])
import numpy as np
N.folda_mm.argtypes = [I]*5+[P,I]*3+[F,F,I]
N.folda_pack.argtypes = [I]*4+[P,I]
N.folda_pack.restype = P
N.folda_free.argtypes = [P]
N.folda_free.restype = None
N.folda_execute.argtypes = [P,I,P,I,P,I,F,F]+[I]*4
B.control.argtypes = [I]*3+[P]*3
B.stripes.argtypes = B.control.argtypes+[I]
B.binding.restype = ct.c_char_p
for lib in (B,N):
    lib.create_queue.argtypes,lib.create_queue.restype = [I],P
    lib.destroy_queue.argtypes,lib.destroy_queue.restype = [P],None
    lib.project.argtypes = [P]+[I]*6+[P]*6
    lib.attention.argtypes = [P]+[I]*4+[P]*9

def ptr(x):
    return x.ctypes.data

def check():
    path = B.binding().decode()
    lanes = N.folda_sme_lanes()
    print(path,lanes)
    if sys.platform!="darwin":
        import os
        assert len(os.sched_getaffinity(0))==4
        assert Path(path).resolve()==Path("../blas/lib/libopenblas.so").resolve()
        B.openblas_get_config.restype = ct.c_char_p
        version = B.openblas_get_config().decode()
        print(version)
        assert "0.3.34" in version
    else:
        assert "Accelerate" in path or "BLAS" in path
        version = "Accelerate"
    rng = np.random.default_rng(1529)
    worst,calls = 0.,0
    for m,n,k in ((1,3,5),(17,51,31),(68,67,129),(128,128,128)):
        for ta,tb in ((0,0),(0,1),(1,0),(1,1)):
            def matrix(r,s,t=False):
                x,y = (s,r) if t else (r,s)
                return rng.standard_normal((x,y+7),dtype=np.float32)
            a,b,c = matrix(m,k,ta),matrix(k,n,tb),matrix(m,n)
            x = a[:,:m].T if ta else a[:,:k]
            y = b[:,:k].T if tb else b[:,:n]
            ref = x.astype("d")@y.astype("d")
            def validate(z,alpha,beta):
                nonlocal worst,calls
                err = float(np.max(np.abs(z[:,:n]-(alpha*ref+beta*c[:,:n]))))
                assert np.array_equal(z[:,n:],c[:,n:]) and err<1e-4,err
                worst,calls = max(worst,err),calls+1
            for engine in ([0,1] if lanes else [0]):
                for alpha,beta in ((1,0),(-0.5,0.75)):
                    z = c.copy()
                    if beta==0:
                        z[:,:n] = np.nan
                    assert not N.folda_mm(m,n,k,ta,tb,ptr(a),a.shape[1],ptr(b),b.shape[1],
                                          ptr(z),z.shape[1],alpha,beta,engine)
                    validate(z,alpha,beta)
            if lanes and m>2*lanes:
                h = N.folda_pack(m,n,k,tb,ptr(b),b.shape[1])
                assert h
                for axis in (0,1,2,3):
                    z = c.copy()
                    assert not N.folda_execute(h,ta,ptr(a),a.shape[1],ptr(z),n+7,1,0,2,2 if axis==2 else 1,axis,1)
                    validate(z,1,0)
                assert N.folda_execute(h,ta,ptr(a),a.shape[1],ptr(z),n-1,1,0,2,1,0,1)==-1
                N.folda_free(h)
    assert not N.folda_pack(1,3,5,0,ptr(b),2)
    print(calls,"checked",worst)
    return dict(lanes=lanes,calls=calls,worst=worst,library=version,binding=Path(path).resolve().name)
