"""Device-calibrated costs and exact resource-constrained cover of FX regions.

Times in ns, storage in bytes. No test inputs or Torch dependency.
"""
from dataclasses import dataclass
from math import isfinite
from statistics import median


@dataclass(frozen=True)
class Shape:
    m: int
    k: int
    q: int
    d: int
    w: int
    terms: int
    slow: int

    def __post_init__(self):
        if not (1<=self.w<=self.q<=8 and 0<=self.slow<=self.q and
                0<=self.terms<=self.q*self.w and min(self.m,self.k,self.d)>0):
            raise ValueError("invalid shape")

    @property
    def n(self):
        return self.w*self.d

    def modes(self,tile,sme,workers):
        rows = (self.m+tile-1)//tile
        result = {"cpu1":(1,0,4,0)}
        p = min(rows,workers)
        if p>1:
            result["cpuN"] = (p,0,4,0)
        if sme:
            result["sme1"] = (1,1,4,0)
            if p>1:
                result["stream"] = (p,p,4,0)
                result["panel"] = (p,p,2,0)
                result["shared"] = (p,p,0,0)
                result["mixed"] = (p,p-1,3,0)
        return result

    def size(self,tile,schedule):
        p,_,axis,_ = schedule
        rows = (self.m+tile-1)//tile
        cols = (self.n+tile-1)//tile
        bank = 4*(cols*tile*self.k+self.q*self.d)+8*self.q*self.w
        arena = (p*tile*(self.k+self.n) if axis==4 else rows*tile*self.k+self.m*self.n)
        return bank,4*arena

    def prep(self,tile):
        aligned = (self.n+tile-1)//tile*tile
        return (1,self.k*aligned,self.n*self.k,self.q*self.w)

    def features(self,tile,schedule):
        p,_,axis,_ = schedule
        m,k,q,d,n = self.m,self.k,self.q,self.d,self.n
        mr,nr = (m+tile-1)//tile,(n+tile-1)//tile
        per_worker = (mr+p-1)//p
        # Row ownership changes the critical path for compute, packing and
        # restoration together. Split-column schedules serialize restoration.
        local = axis in (2,4)
        tiles = per_worker*nr if local else (mr*nr+p-1)//p
        rows = min(m,per_worker*tile) if local else m
        edges = (per_worker if n%tile else 0)+(nr if m%tile else 0)
        return (1,p-1,tiles*k*tile*tile,rows*k,k*nr*tile,
                edges*tile*tile,rows*q*d,rows*self.terms*d,rows*self.slow)


def fit(points):
    """Relative least squares with nonnegative rates, by coordinate descent."""
    if not points or any(not isfinite(t) or t<=0 for x,t in points):
        raise ValueError("empty or invalid calibration")
    x = [tuple(a/t for a in v) for v,t in points]
    columns = list(zip(*x))
    coeff = [0.]*len(columns)
    residual = [1.]*len(points)
    norms = [sum(a*a for a in col) for col in columns]
    for _ in range(120):
        for j,(col,norm) in enumerate(zip(columns,norms)):
            if norm:
                change = max(-coeff[j],sum(a*b for a,b in zip(col,residual))/norm)
                coeff[j] += change
                residual = [b-change*a for a,b in zip(col,residual)]
    return coeff


def predict(weights,x):
    if len(weights)!=len(x):
        raise ValueError("wrong feature count")
    return max(1.,sum(a*b for a,b in zip(weights,x)))


def train(records,tile,sme,workers):
    prep,samples = [],{}
    for record in records:
        shape = Shape(*record["shape"])
        prep.append((shape.prep(tile),median(record["pack_ns"])))
        modes = shape.modes(tile,sme,workers)
        for name,args in modes.items():
            samples.setdefault(name,[]).append((shape.features(tile,args),
                                               median(record["forward"][name][2:])))
    return dict(pack=fit(prep),rates={name:fit(points) for name,points in samples.items()})


@dataclass(frozen=True)
class Option:
    key: str
    mask: int
    bank: int
    arena: int
    prepare: float
    forward: float

    def cost(self,calls):
        return self.prepare+calls*self.forward


def options(prefix,mask,shape,model):
    tile,workers,sme = model["tile"],model["workers"],model["sme"]
    price = predict(model["pack"],shape.prep(tile))
    for mode,args in shape.modes(tile,sme,workers).items():
        if mode not in model["rates"]:
            continue
        t = predict(model["rates"][mode],shape.features(tile,args))
        yield Option(prefix+"."+mode,mask,*shape.size(tile,args),price,t)


@dataclass(frozen=True)
class Label:
    bank: int = 0
    arena: int = 0
    ns: float = 0.
    keys: tuple = ()


def _insert(frontier,item):
    """Componentwise dominance is preserved by sum, max and sum."""
    for a in frontier:
        if a.ns<=item.ns and a.bank<=item.bank and a.arena<=item.arena:
            return
    frontier[:] = [a for a in frontier if a.ns<item.ns or a.bank<item.bank or a.arena<item.arena]
    frontier.append(item)


def solve(regions,calls,limit=None):
    """regions contains (head count, candidate groups) in execution order.

    A candidate mask is local to one region. Every head must be covered
    exactly once. Resident banks add, one scratch arena is reused globally.
    """
    if type(calls)!=int or calls<1 or (limit is not None and (type(limit)!=int or limit<0)):
        raise ValueError("invalid horizon or budget")
    labels = [Label()]
    for q,choices in regions:
        if not 1<=q<=8:
            raise ValueError("invalid region")
        full = (1<<q)-1
        by_first = [[] for _ in range(q)]
        for a in choices:
            if (not 0<a.mask<=full or min(a.bank,a.arena,a.prepare,a.forward)<0 or
                    not isfinite(a.cost(calls))):
                raise ValueError("invalid option")
            by_first[(a.mask & -a.mask).bit_length()-1].append(a)
        dp = [[] for _ in range(full+1)]
        dp[0] = labels
        for mask in range(full):
            if not dp[mask]:
                continue
            left = full^mask
            first = (left & -left).bit_length()-1
            for a in by_first[first]:
                if a.mask & mask:
                    continue
                target = dp[mask|a.mask]
                for old in dp[mask]:
                    bank,arena = old.bank+a.bank,max(old.arena,a.arena)
                    if limit is not None and bank+arena>limit:
                        continue
                    ns = old.ns+a.cost(calls)
                    if limit is None and target:
                        if ns>=target[0].ns:
                            continue
                        target.clear()
                    _insert(target,Label(bank,arena,ns,old.keys+(a.key,)))
        labels = dp[full]
        if not labels:
            return None
    return min(labels,key=lambda a:(a.ns,a.bank+a.arena))
