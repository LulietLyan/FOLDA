"""Frozen paired-replay protocol. No dependency on measured test latencies."""
from itertools import combinations
from math import log
from statistics import median

from range_policy import domain,fit,finalists,GROUPS,WORKERS,DIM
from row_layout import Layout,shortlist,uncertainty

TRAIN = (80,288,480)
TEST = (128,157,311,512)
LAYOUT = Layout(GROUPS,WORKERS,DIM,256)  # ggml KV/mask padding, in tokens


def probes(d):
    limit = min(d.rows,d.slot//d.tokens)
    for h in sorted({min(limit,h) for h in (d.tile,d.tile*d.heads-1,d.tile*d.heads,limit) if h>0}):
        for p in (0,1):
            for bank in (False,True):
                yield dict(name=f"{h}-{p}-{int(bank)}",pipeline=p,bank=bank,cuts=d.uniform(h))


def times(record):
    return {k:median(v[2:]) for k,v in record["times"].items()}


def fit_profile(records,tile):
    samples = [[],[]]
    for record in records:
        d = domain(record["n"],tile)
        y = times(record)
        for plan in probes(d):
            p = plan["pipeline"]
            x = LAYOUT.features(d,p,plan["bank"],plan["cuts"])
            samples[p].append((x,y[plan["name"]]))
    rates = list(map(fit,samples))
    pairs = []
    for record in records:
        d = domain(record["n"],tile)
        y = times(record)
        matched = {}
        for plan in probes(d):
            p,cuts = plan["pipeline"],plan["cuts"]
            x = LAYOUT.cost(d,p,plan["bank"],cuts,rates[p])
            matched.setdefault(cuts,[]).append((x,y[plan["name"]]))
        for group in matched.values():
            pairs.extend((log(a/b),log(u/v)) for (a,u),(b,v) in combinations(group,2))
    return dict(tile=tile,rates=rates,tolerance=uncertainty(pairs))


def compile_plans(d,profile):
    plans = LAYOUT.candidates(d,profile["rates"])
    return plans,shortlist(plans,profile["tolerance"])


def legacy(d,rates):
    return [dict(x,name="old"+x["name"],bank=False) for x in finalists(d,rates)]


def winner(plans,record):
    y = times(record)
    return min(plans,key=lambda x:(y[x["name"]],x["ticks"],x["name"]))["name"]


def catalog(plans,previous):
    # Include a same-cuts counterfactual for each predicted optimum.
    modes = {}
    aliases = {}
    seen = {}
    def add(x):
        key = x["pipeline"],x["bank"],tuple(x["cuts"])
        aliases[x["name"]] = seen.setdefault(key,x["name"])
        modes.setdefault(seen[key],x)
    for x in plans+previous:
        add(x)
    best = plans[0]
    add(dict(best,name=("pair" if best["bank"] else "bankpair")+str(best["pipeline"]),bank=not best["bank"]))
    return modes,aliases
