"""Choose between group parallelism and within-group pipelining.

The input price is one complete group including all matrix and map phases.
A lane owns one group at a time. Independent lanes are assumed equally fast.
"""
from dataclasses import dataclass
from math import isfinite
from statistics import median


@dataclass(frozen=True)
class Schedule:
    name: str
    threads: int
    score_bytes: int
    group_ns: float

    def cost(self,groups,workers,score_limit=None):
        if (type(self.threads)!=int or self.threads<1 or type(self.score_bytes)!=int or
                self.score_bytes<1 or not isfinite(self.group_ns) or self.group_ns<=0):
            raise ValueError("invalid schedule")
        lanes = min(groups,workers//self.threads)
        if not lanes or (score_limit is not None and self.score_bytes*lanes>score_limit):
            return None
        waves = (groups+lanes-1)//lanes
        return dict(lanes=lanes,waves=waves,score_bytes=lanes*self.score_bytes,
                    group_ns=self.group_ns,layer_ns=waves*self.group_ns)


def select(candidates,groups,workers,score_limit=None):
    if (any(type(v)!=int or v<=0 for v in (groups,workers)) or
            (score_limit is not None and (type(score_limit)!=int or score_limit<0))):
        raise ValueError("invalid geometry")
    costs = {}
    for c in candidates:
        cost = c.cost(groups,workers,score_limit)
        if cost is not None:
            if c.name in costs:
                raise ValueError("duplicate mode")
            costs[c.name] = cost
    if not costs:
        raise ValueError("no feasible schedule")
    best = min(costs,key=lambda m:(costs[m]["layer_ns"],costs[m]["score_bytes"],m))
    return dict(groups=groups,workers=workers,choice=best,costs=costs)


def candidates(test,record):
    """Only validated complete calls enter the native implementation menu."""
    for mode,threads in (("sync128",1),("wave",2),("joint",2)):
        name = "native."+mode
        errors = record["pre"][name]+record["post"][name]
        if len(errors)!=6 or not all(0<=v<1.e-4 for v in errors):
            continue
        ns = median(median(r["times"][name][5:]) for r in record["raw"])
        yield Schedule(mode,threads,test["plans"][mode]["extent"],ns)
