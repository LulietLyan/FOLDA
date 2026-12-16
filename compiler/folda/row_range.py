"""Exact minimum of a calibrated staircase cost over every integer row partition.

The hardware rounds matrix work, not the set of legal cuts. A fixed-width
plateau admits sliding minima by residue. All costs use integer ticks.
"""
from collections import deque
from dataclasses import dataclass
from math import isfinite

TICKS = 1024


def ceildiv(a,b):
    return (a+b-1)//b


@dataclass(frozen=True)
class Domain:
    tokens: int
    heads: int          # query heads per KV group
    tile: int           # native matrix tile edge in FP32 elements
    slot: int           # max score elements per execution thread

    def __post_init__(self):
        if any(type(x)!=int or x<1 for x in (self.tokens,self.heads,self.tile,self.slot)):
            raise ValueError("invalid attention geometry")
        if self.tokens>self.slot:
            raise ValueError("insufficient storage for the last row")

    @property
    def rows(self):
        return self.tokens*self.heads

    def width(self,j):
        return min(self.tokens,self.tile*ceildiv(j,self.heads*self.tile))

    def uniform(self,height):
        if type(height)!=int or not 1<=height<=self.rows:
            raise ValueError("invalid height")
        return tuple(range(height,self.rows,height))+(self.rows,)

    def spans(self,cuts):
        start = 0
        for end in cuts:
            if type(end)!=int or not start<end<=self.rows:
                raise ValueError("unmatched row coverage")
            width = self.width(end)
            if (end-start)*width>self.slot:
                raise ValueError("tile exceeds score slot")
            yield start,end,width
            start = end
        if start!=self.rows:
            raise ValueError("incomplete partition")

    def feasible_heights(self):
        # Only the last full tile and the remainder can be maximal.
        for h in range(1,self.rows+1):
            full,tail = divmod(self.rows,h)
            if max(h*self.width(full*h),tail*self.tokens)<=self.slot:
                yield h

    def lower(self,cuts,pipeline):
        """Construct scores, map, waits and consumers, with alternating banks."""
        spans = list(self.spans(cuts))
        extent = max((j-i)*w for i,j,w in spans)
        tiles = [(i,j-i,0,w) for i,j,w in spans]
        steps = []
        def emit(op,idx):
            offset = extent*(idx%2) if pipeline else 0
            steps.append((op,idx,0,tiles[idx][1],offset))
        for k in range(len(tiles)):
            emit(0,k)
            if pipeline and k:
                emit(2,k-1)
            emit(1,k)
            if pipeline and k:
                emit(3,k-1)
            if not pipeline:
                emit(2,k)
                emit(3,k)
        if pipeline:
            emit(2,len(tiles)-1)
            emit(3,len(tiles)-1)
        return dict(tiles=tiles,steps=steps,extent=4*extent*(2 if pipeline else 1))

    def features(self,cuts):
        # Constant across partitions: visible softmax work and row count.
        v = [self.heads*self.tokens*(self.tokens+1)//2,self.rows,0,0,0,0,0,0]
        t = self.tile
        for i,j,w in self.spans(cuts):
            h = j-i
            v[2] += 1
            v[3] += w
            v[4] += h*w
            v[5] += ceildiv(h,t)*t*w
            v[6] += w*int(h%t!=0)
            v[7] += h*w*((i==0)+(j==self.rows))
        return tuple(v)


def price(rates):
    if len(rates)!=8 or any(not isfinite(x) or x<0 for x in rates):
        raise ValueError("invalid device profile")
    return tuple(round(x*TICKS) for x in rates)


def score(domain,cuts,rates):
    return sum(x*y for x,y in zip(domain.features(cuts),price(rates)))


class _Minima:
    """Each leaf stores the minimum of a sliding window for one residue."""
    def __init__(self,period):
        self.queues = [deque() for _ in range(period)]
        self.base = 1<<(period-1).bit_length()
        self.inf = (float('inf'),0)
        self.tree = [self.inf]*(2*self.base)

    def refresh(self,r):
        i = self.base+r
        queue = self.queues[r]
        self.tree[i] = queue[0] if queue else self.inf
        while i>1:
            i //= 2
            self.tree[i] = min(self.tree[2*i],self.tree[2*i+1])

    def add(self,r,v,i):
        q = self.queues[r]
        while q and q[-1][0]>v:
            q.pop()
        q.append((v,i))
        if len(q)==1:
            self.refresh(r)

    def discard(self,r,i):
        q = self.queues[r]
        if q and q[0][1]==i:
            q.popleft()
            self.refresh(r)

    def query(self,left,right):
        a,b = self.base+left,self.base+right
        best = self.inf
        while a<b:
            if a%2:
                best = min(best,self.tree[a])
                a += 1
            if b%2:
                b -= 1
                best = min(best,self.tree[b])
            a,b = a//2,b//2
        return best


def optimize(domain,rates):
    """Shortest path over *all* legal cuts without materializing the edges."""
    visible,row,launch,pack,cell,padded,tail,edge = price(rates)
    m,t = domain.rows,domain.tile
    costs,parents = [0],[-1]
    previous = None
    inserts = legal = 0
    for j in range(1,m+1):
        w = domain.width(j)
        low = max(0,j-domain.slot//w)
        legal += j-low
        # First tile is compared separately. Rebuild only at key steps
        # and for the terminal drain term when its slope changes.
        a = w*(cell+edge*int(j==m))
        b = w*padded*t
        if previous!=(w,a):
            windows = _Minima(t)
            left = first = max(1,low)
            previous = w,a
        else:
            while left<low:
                windows.discard(left%t,left)
                left += 1
            first = j-1
        for i in range(first,j):
            windows.add(i%t,costs[i]-a*i-b*(i//t),i)
            inserts += 1
        r = j%t
        # ceil((j-i)/t) = floor(j/t)-floor(i/t)+[r_i<r_j].
        lt,i_lt = windows.query(0,r)
        eq,i_eq = windows.tree[windows.base+r]
        gt,i_gt = windows.query(r+1,t)
        best = min((lt+b+tail*w,i_lt),(eq,i_eq),(gt+tail*w,i_gt))
        if not low:
            best = min(best,(edge*w*j+(b+tail*w if r else 0),0))
        costs.append(best[0]+launch+pack*w+a*j+b*(j//t))
        parents.append(best[1])
    saved = []
    j = m
    while j:
        saved.append(j)
        j = parents[j]
    cuts = tuple(reversed(saved))
    value = costs[-1]+visible*domain.heads*domain.tokens*(domain.tokens+1)//2+row*m
    if value!=score(domain,cuts,rates):
        raise ArithmeticError("invalid optimal path")
    return dict(cuts=cuts,ticks=value,edges=legal,inserts=inserts)


def regular(domain,rates):
    """Best constant height under the same model. Sum by endpoint plateaus."""
    v,r,a,b,c,d,e,f = price(rates)
    m,t = domain.rows,domain.tile
    k = domain.heads*t
    def objective(h):
        count,last = divmod(m,h)
        # Sum of rounded widths of full blocks, then charge the remainder.
        # Iterate the shorter of the two sets (blocks or key plateaus).
        if count<=ceildiv(m,k):
            widths = sum(domain.width(x*h) for x in range(1,count+1))
        else:
            widths = 0
            before = 0
            for j in range(k,m+k,k):
                after = min(count,j//h)
                widths += (after-before)*domain.width(j)
                before = after
        def unit(height):
            return b+c*height+d*ceildiv(height,t)*t+e*(height%t!=0)
        value = a*count+unit(h)*widths+f*h*domain.width(h)
        if last:
            value += a+unit(last)*domain.tokens
        return value+f*(last or h)*domain.tokens
    cost,h = min((objective(h),h) for h in domain.feasible_heights())
    cuts = domain.uniform(h)
    total = cost+v*domain.heads*domain.tokens*(domain.tokens+1)//2+r*m
    if score(domain,cuts,rates)!=total:
        raise ArithmeticError("invalid regular cost")
    return dict(cuts=cuts,height=h,ticks=total)


def probes(d):
    """O(log M) calibration shapes, including aligned and partial matrix tiles."""
    limit = min(d.rows,d.slot//d.tokens)
    heights = {limit,max(1,limit-1)}
    s = d.tile
    while s<=limit:
        heights.update((s,max(1,s-1)))
        s *= 2
    return sorted(heights)


def finalists(d,rates):
    plans = {}
    for p in (0,1):
        for name,solver in (("free",optimize),("equal",regular)):
            result = solver(d,rates[p])
            identity = (p,tuple(result["cuts"]))
            if identity not in plans:
                plans[identity] = dict(name=name+str(p),pipeline=p,**result)
    return list(plans.values())
