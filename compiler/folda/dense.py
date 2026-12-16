"""Cost-guided FP32 tile assignment. Times include launching the team."""
from statistics import median


def cooperative(mr,nr,times,budget):
    """Estimate cuts from pure-engine pilots, then price actual mixed teams."""
    if min(mr,nr,budget)<1:
        raise ValueError("positive panel counts and worker budget required")
    total = mr*nr
    plans = {}
    if total<budget:
        return plans
    if mr>=budget:
        plans["panel"] = (budget,budget,2,0)
    for s in range(1,budget):
        tv = times[f"cpu{budget-s}"]
        ts = times[f"sme{s}"]
        if min(tv,ts)<=0:
            raise ValueError("timings must be positive")
        cut = min(total-(budget-s),max(s,round(total*tv/(tv+ts))))
        for axis in (0,1):
            plans[f"mix{s}"+"mn"[axis]] = (budget,s,axis,cut)
        plans[f"queue{s}"] = (budget,s,3,0)
    return plans


def calibrate(mr,nr,budget,has_sme,measure):
    """measure(plans) returns four per-plan samples, the first a warm-up."""
    plans = {}
    for p in range(1,min(budget,mr*nr)+1):
        plans[f"cpu{p}"] = (p,0,0,0)
        if has_sme:
            plans[f"sme{p}"] = (p,p,0,0)
    def price(raw):
        if any(len(t)!=4 or min(t)<=0 for t in raw.values()):
            raise ValueError("invalid pilot")
        return {name:median(t[1:]) for name,t in raw.items()}
    pilot = measure(plans)
    if has_sme:
        extra = cooperative(mr,nr,price(pilot),budget)
        if extra:
            plans.update(extra)
            pilot.update(measure(extra))
    if plans.keys()!=pilot.keys() or not pilot:
        raise ValueError("incomplete pilot")
    costs = price(pilot)
    return min(costs,key=costs.get),plans,pilot
