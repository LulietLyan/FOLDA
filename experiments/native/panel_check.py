"""Validate reuse across rectangular prefixes with both storage orders and odd strides."""
import ctypes as c
from pathlib import Path
import sys
import numpy as np


def check(lib):
    i,p = c.c_int,c.c_void_p
    lib.folda_repack.argtypes = [c.POINTER(p),i,i,i,p,i]
    lib.folda_rectangle.argtypes = [p,i,i,i,p,p]
    lib.folda_free.argtypes,lib.folda_free.restype = [p],None
    rng = np.random.default_rng(91237)
    plan = p()
    worst = 0.
    try:
        for n,k in ((93,107),(11,3),(67,97),(129,41)):
            b = rng.uniform(-.25,.25,(k,n)).astype("f")
            for tb,x in enumerate((b,b.T)):
                # np.pad can preserve a transposed array's Fortran order.
                storage = np.ascontiguousarray(np.pad(x,((0,0),(0,7)),constant_values=np.nan))
                if lib.folda_repack(c.byref(plan),n,k,tb,storage.ctypes.data,storage.shape[1]):
                    raise RuntimeError("repack")
                storage.fill(np.nan)
                for rows,width,depth in ((35,n,k),(3,n-2,k-1),(71,1,k),(13,n,1)):
                    a = rng.uniform(-.25,.25,(rows,depth)).astype("f")
                    y = np.full((rows,width),np.nan,"f")
                    args = (a.ctypes.data,y.ctypes.data)
                    if lib.folda_rectangle(plan,rows,width,depth,*args):
                        raise RuntimeError("prefix")
                    for typ in ("f","d"):
                        ref = np.einsum("ik,kj->ij",a.astype(typ),b[:depth,:width].astype(typ),optimize=False)
                        err = float(np.abs(y-ref).max())
                        if not 0<=err<1.e-4:
                            raise ArithmeticError((n,k,tb,rows,width,depth,err))
                        worst = max(worst,err)
                for width,depth in ((n+1,k),(n,k+1),(0,1)):
                    if lib.folda_rectangle(plan,1,width,depth,*args)==0:
                        raise RuntimeError("accepted invalid prefix")
        if lib.folda_repack(c.byref(plan),1,1,1,None,1)==0 or plan.value:
            raise RuntimeError("stale bank")
    finally:
        lib.folda_free(plan)
    print("32 prefixes checked, maximum absolute error",worst)


if __name__=="__main__":
    check(c.CDLL(str(Path(sys.argv[1]).resolve())))
