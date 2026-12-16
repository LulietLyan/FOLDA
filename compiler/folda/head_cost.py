"""Physical plans and controls for exact, whole-head observations."""
from statistics import median


def schedules(m,n,tile,sme,workers):
    """Direct, rank and intermediate widths use the same engine rules."""
    panels = (m+tile-1)//tile
    tasks = panels*((n+tile-1)//tile)
    options = {}
    for p in sorted({1,min(2,workers),workers}):
        if p>tasks:
            continue
        if p in (1,workers) or not sme:
            options[f"cpu{p}"] = (p,0,0,0)
        if sme:
            options[f"sme{p}"] = (p,p,0,0)
            if 1<p<=panels:
                options[f"panel{p}"] = (p,p,2,0)
    if sme and workers>1 and workers<=tasks:
        options["queue"] = (workers,workers-1,3,0)
    return options


def policies(pilot,legal,q):
    """All decisions use pilot forwards only. Rows are representation widths."""
    costs = {a:median(t[1:]) for a,t in pilot.items() if a in legal}
    if not costs:
        return {}
    widths = {a:int(a.split(".")[0]) for a in costs}
    def best(keys):
        return min(keys,key=costs.get)
    def fixed(w):
        return best(a for a in costs if widths[a]==w)
    ans = dict(joint=best(costs),rank=fixed(min(widths.values())))
    if q in widths.values():
        ans["independent"] = fixed(q)
    endpoints = [a for a in costs if widths[a] in (q,min(widths.values()))]
    ans["endpoints"] = best(endpoints)
    for engine in ("sme1","cpu1"):
        same = [a for a in costs if a.endswith("."+engine)]
        if {widths[a] for a in same}==set(widths.values()):
            ans["staged"] = fixed(widths[best(same)])
            break
    return ans


def tile_frontier(widths,d,tile):
    """One largest width per padded column count, for a fixed decoder chain.

    A heuristic for elapsed time. In a model charging only padded products
    and non-increasing reconstruction work this is a dominance reduction.
    It can increase scratch, change cache behavior and affect rounding.
    """
    if min(d,tile)<1:
        raise ValueError("invalid tile")
    last = {}
    for width in sorted(widths):
        if width<=0:
            raise ValueError("nonpositive width")
        last[(width*d+tile-1)//tile] = width
    return tuple(last.values())
