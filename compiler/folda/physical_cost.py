"""Piecewise prices for Arm readout operators. No processor names in decisions."""
from bisect import bisect_left
from dataclasses import dataclass
from math import isfinite
from statistics import median


@dataclass(frozen=True)
class Kernel:
    # Contracts describe implementations, not assumed limits of the ISA.
    name: str
    rows: int = 1
    capacity: int = 0
    alignment: int = 1
    max_outputs: int = 0
    full_rows: bool = False

    def accepts(self,m,k,q,w):
        return (1<=w<=q and (not self.max_outputs or q<=self.max_outputs) and
                (not self.capacity or self.rows*w<=self.capacity) and
                (not self.full_rows or m%self.rows==0) and k%self.alignment==0 and
                (self.name!="mv" or w>1))


def bracket(grid,x):
    """Convex interpolation only. Never extrapolate to unsupported shapes."""
    i = bisect_left(grid,x)
    if i==len(grid) or x<grid[0]:
        return ()
    if grid[i]==x:
        return ((x,1.),)
    lo,hi = grid[i-1],grid[i]
    f = (x-lo)/(hi-lo)
    return ((lo,1-f),(hi,f))


class Surface:
    """Each q, encoded width and implementation has its own M by K surface."""
    def __init__(self,profile):
        self.signature = profile["signature"]
        self.kernels = tuple(Kernel(**v) for v in self.signature["kernels"])
        self.values = {}
        for p in profile["points"]:
            for name,samples in p["ns"].items():
                width,impl = name.split(".")
                val = median(samples[profile["warm"]:])
                key = p["m"],p["k"],p["q"],int(width),impl
                if key in self.values or not isfinite(val) or val<=0:
                    raise ValueError("invalid calibration point")
                self.values[key] = val
        self.m = sorted({i[0] for i in self.values})
        self.k = sorted({i[1] for i in self.values})

    def prices(self,m,k,q,w):
        ms,ks = bracket(self.m,m),bracket(self.k,k)
        if not ms or not ks:
            return {}
        result = {}
        for rule in self.kernels:
            if not rule.accepts(m,k,q,w):
                continue
            try:
                result[rule.name] = sum(u*v*self.values[i,j,q,w,rule.name]
                                        for i,u in ms for j,v in ks)
            except KeyError:
                continue
        return result


def interaction(direct,shared,other_direct,other_shared):
    """Additional cost of sharing with the second kernel relative to the first."""
    return (other_shared-other_direct)-(shared-direct)


def split_bound(n,rank,prices):
    """Lower bound every nontrivial split in the additive model.

    Relax identities to group sizes a and positive executed widths w.
    Rank subadditivity implies sum(w) >= rank. A relaxed width need
    not occur for any actual subset, so its inclusion can only help
    the relaxed optimum. Skip unpriced options in BOTH problems.
    """
    if not 0<=rank<=n or n<1:
        raise ValueError("invalid dimensions")
    inf = float("inf")
    base = [[inf]*(rank+1) for _ in range(n+1)]
    base[0][0] = 0.
    costs = [(a,w,min(prices(a,w).values(),default=inf))
             for a in range(1,n) for w in range(1,a+1)]
    # Base[t][d] covers t outputs with at least d total directions.
    # No a=n term, so the final state necessarily contains >=2 groups.
    for t in range(1,n+1):
        for a,w,c in costs:
            if a>t:
                break
            for d in range(min(t,rank)+1):
                base[t][d] = min(base[t][d],c+base[t-a][max(0,d-w)])
    return base[n][rank]
