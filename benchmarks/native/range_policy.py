"""Shared policy and protocol. All measured timings are supplied by the caller."""
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"compiler/folda"))
from row_range import Domain,optimize,regular
from graph_cost import fit

TRAIN = (80,160,288,416,480)
TEST = (64,96,128,192,223,256,384,512)
WORKERS,GROUPS,HEADS,DIM = 4,8,4,128
SLOT = 65536  # 1 MiB total FP32 scores over four workers


def domain(n,t):
    return Domain(n,HEADS,t,SLOT)


def probes(d):
    """O(log M) calibration shapes, including aligned and partial matrix tiles."""
    limit = min(d.rows,d.slot//d.tokens)
    heights = {limit,max(1,limit-1)}
    s = d.tile
    while s<=limit:
        heights.update((s,max(1,s-1)))
        s *= 2
    return sorted(heights)


def train(records,tile):
    points = {0:[],1:[]}
    for record in records:
        d = domain(record["n"],tile)
        for p in (0,1):
            for h in probes(d):
                key = f"{p}-{h}"
                x = d.features(d.uniform(h))
                points[p].append((x,median(record["times"][key][2:])))
    return [fit(points[p]) for p in (0,1)]


def finalists(d,rates):
    plans = {}
    for p in (0,1):
        for name,solver in (("free",optimize),("equal",regular)):
            result = solver(d,rates[p])
            identity = (p,tuple(result["cuts"]))
            if identity not in plans:
                plans[identity] = dict(name=name+str(p),pipeline=p,**result)
    return list(plans.values())


def pick(plans,trial):
    legal = [p for p in plans if all(0<=x<1.e-4 for x in trial["errors"][p["name"]])]
    if not legal:
        raise ValueError("all finalists failed validation")
    return min(legal,key=lambda p:(median(trial["times"][p["name"]][2:]),p["ticks"],p["name"]))


def catalog(d,plans,previous):
    """Evaluation only. Selection has already been frozen."""
    entries = {}
    for p in (0,1):
        for h in d.feasible_heights():
            entries[f"h{p}-{h}"] = (p,d.uniform(h))
    for plan in plans:
        entries[plan["name"]] = (plan["pipeline"],tuple(plan["cuts"]))
    if previous:
        for name in ("joint","wave","sync128"):
            entries[name] = (int(name!="sync128"),None)
    return entries


def generate(d,entries,previous=None):
    result,alias,identities = {},{},{}
    for name,(p,cuts) in entries.items():
        plan = d.lower(cuts,p) if cuts else previous["plans"][name]
        if plan["extent"]>4*d.slot*(p+1):
            raise ValueError("score budget")
        key = p,tuple(map(tuple,plan["tiles"])),tuple(map(tuple,plan["steps"]))
        label = identities.setdefault(key,name)
        alias[name] = label
        result[label] = (p,plan)
    return result,alias
