"""Compile ordered visible row intervals into bounded score tiles, one KV group."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Tile:
    start: int
    rows: int
    lo: int
    hi: int

    @property
    def area(self):
        return (self.hi-self.lo)*((self.rows+15)//16*16)


def visible(tokens, group, keys, window=0):
    """Query order [token, head]. Query tokens are the last tokens in KV."""
    if not (0 < tokens <= keys and group > 0 and window >= 0):
        raise ValueError("invalid prefix or window")
    return [(max(0, end-window) if window else 0, end)
            for end in range(keys-tokens+1, keys+1) for _ in range(group)]


def cover(intervals, keys, block=256, capacity=None, penalty=0):
    """Minimize total rounded matrix area plus a launch cost in score elements.

    A cut must be on a 16-row boundary, except at the final row. A tile's two
    GEMMs see the same aligned bounding interval. Softmax masks both ends.
    """
    n = len(intervals)
    if (not n or keys % 64 or block <= 0 or block % 16 or penalty < 0
            or any(not 0 <= l < h <= keys for l,h in intervals)):
        raise ValueError("invalid geometry")
    def bound(i, j):
        a,b = intervals[i:j], 64
        return Tile(i,j-i,min(l for l,h in a)//b*b,(max(h for l,h in a)+b-1)//b*b)
    if capacity is None:
        return [bound(i, min(n, i+block)) for i in range(0, n, block)]
    costs = {0: 0}
    prev = {}
    for i in range(0,n,16):
        if i not in costs:
            continue
        lo,hi = keys,0
        for j in range(i, min(n, i+block), 16):
            t = bound(j, min(n,j+16))
            lo,hi = min(t.lo,lo),max(t.hi,hi)
            end = j+t.rows
            candidate = Tile(i, end-i, lo, hi)
            if candidate.area > capacity:
                break
            score = costs[i]+candidate.area+penalty
            if score < costs.get(end, float("inf")):
                costs[end] = score
                prev[end] = candidate
    if n not in prev:
        raise ValueError("even a minimal tile exceeds the workspace budget")
    tiles = []
    while n:
        tiles.append(prev[n])
        n = prev[n].start
    return tiles[::-1]


def schedule(tiles, overlap):
    """Place probability reads between the next launch and slot reuse."""
    for i in range(len(tiles)):
        slot = i % (2 if overlap else 1)
        yield "score", i, slot
        if overlap and i:
            yield "join", i-1, 1-slot
        yield "softmax", i, slot
        if not overlap:
            yield "join", i, slot
            yield "value", i, slot
        elif i:
            yield "value", i-1, 1-slot
    if tiles and overlap:
        i = len(tiles)-1
        yield "join", i, i%2
        yield "value", i, i%2


def peak(tiles):
    """Peak score storage for the two-stage order, in elements."""
    return max(t.area+(tiles[i-1].area if i else 0) for i,t in enumerate(tiles))


def live_cover(intervals, keys, block, budget, penalty):
    """Shortest path subject to a bound on consecutive live areas.

    Each state remembers the last tile of a prefix. Only that tile can
    interfere with the next allocation. A smaller last area at no greater
    prefix cost dominates a larger one.
    """
    units = cover(intervals, keys, 16)
    if budget <= 0 or block <= 0 or block % 16 or penalty < 0:
        raise ValueError("invalid live budget")
    frontier = [[] for _ in range(len(units)+1)]
    frontier[0].append((0, 0, None))
    for i in range(len(units)):
        lo,hi = keys,0
        best = float("inf")
        # At the same end boundary, later insertion gives a smaller last tile.
        feasible = []
        for area,cost,path in reversed(frontier[i]):
            if cost < best:
                feasible.append((area,cost,path))
                best = cost
        for j in range(i,min(i+block//16,len(units))):
            t = units[j]
            lo,hi = min(lo,t.lo),max(hi,t.hi)
            z = Tile(i*16, t.start+t.rows-i*16,lo,hi)
            while feasible and feasible[-1][0]+z.area > budget:
                feasible.pop()
            if not feasible:
                break
            _,cost,path = feasible[-1]
            frontier[j+1].append((z.area, cost+z.area+penalty, (z,path)))
    if not frontier[-1]:
        raise ValueError("insufficient space to overlap adjacent tiles")
    _,_,path = min(frontier[-1],key=lambda x:x[1])
    out = []
    while path is not None:
        z,path = path
        out.append(z)
    return out[::-1]


def pipeline_cover(intervals, keys, dim, block, budget, penalty, vector_weight=192):
    """Optimize the two-slot event order with costs for overlapping three tiles.

    In addition to the two GEMMs and launch charge per tile, charge only
    Softmax work that exceeds the previous value GEMM plus the next score GEMM.
    State = previous and current rectangles. Ties prefer smoother work sizes.
    """
    if dim <= 0 or block <= 0 or block % 16 or budget <= 0 or min(vector_weight,penalty)<0:
        raise ValueError("invalid pipeline cost or capacity")
    units = cover(intervals, keys, 16)
    count = len(units)
    prefix = [0]
    for a,b in intervals:
        prefix.append(prefix[-1]+b-a)
    # Each boundary maps (current tile start, previous GEMM cost) to
    # (objective, tie-breaker, current GEMM, vector work, linked history).
    tables = [{} for _ in range(count+1)]
    tables[0][(0,0)] = (0,0,0,0,None)
    for i in range(count):
        lo,hi = keys,0
        # A transition can retain just one path for each current GEMM cost.
        groups = {}
        for (_,prev),(cost,tie,cur,vec,path) in tables[i].items():
            groups.setdefault(cur,[]).append((cost,tie,vec-prev,path))
        tables[i].clear()
        for j in range(i,min(i+block//16,count)):
            t = units[j]
            lo,hi = min(t.lo,lo),max(t.hi,hi)
            z = Tile(i*16,t.start+t.rows-i*16,lo,hi)
            area = z.area
            if area > budget:
                break
            nxt = area*dim
            vwork = (prefix[t.start+t.rows]-prefix[i*16])*vector_weight
            for cur,paths in groups.items():
                if cur+nxt > budget*dim:
                    continue
                best = None
                for cost,tie,delta,path in paths:
                    score = cost + max(0,delta-nxt)
                    if best is None or (score,tie) < best[:2]:
                        best = (score,tie,path)
                tables[j+1][i,cur] = (best[0]+2*nxt+penalty*128,
                                      best[1]+(abs(cur-nxt) if cur else 0),
                                      nxt,vwork,(z,best[2]))
    if not tables[count]:
        raise ValueError("insufficient pipeline space")
    best = min(tables[count].items(),key=lambda kv:(
        kv[1][0]+max(0,kv[1][3]-kv[0][1]),kv[1][1]))
    out = []
    path = best[1][-1]
    while path is not None:
        t,path = path
        out.append(t)
    return out[::-1]
