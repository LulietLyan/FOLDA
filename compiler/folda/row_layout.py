"""Joint pricing of causal cuts, KV panel lifetime and execution mode.

One rate vector per team topology. The piecewise-linear prefix solver still
sees eight prices. Terms independent of the cuts are added back before ranking.
"""
from dataclasses import dataclass
from math import isfinite, log
from statistics import median

if __package__:
    from .row_range import TICKS, ceildiv, optimize, regular, score
else:
    from row_range import TICKS, ceildiv, optimize, regular, score


@dataclass(frozen=True)
class Layout:
    groups: int
    workers: int
    dim: int
    mask_quantum: int

    def __post_init__(self):
        if any(type(v)!=int or v<1 for v in vars(self).values()):
            raise ValueError("invalid layout geometry")

    def waves(self,p):
        if type(p)!=int or p not in (0,1):
            raise ValueError("unexpected pipeline")
        lanes = self.workers//(1+p)
        if not lanes:
            raise ValueError("infeasible team")
        return ceildiv(self.groups,lanes)

    def traffic(self,d,p,bank):
        # FP32 bytes written/read logically, not measured cache misses.
        n,t = d.tokens,d.tile
        waves = self.waves(p)
        lanes = min(self.groups,self.workers//(1+p))
        mask = 4*ceildiv(n,lanes)*ceildiv(n,self.mask_quantum)*self.mask_quantum
        # A bank holds [ceil(n/t),dim,t] and [ceil(dim/t),n,t].
        panels = 4*t*(ceildiv(n,t)*self.dim+ceildiv(self.dim,t)*n)
        gather = 4*2*n*self.dim
        return (mask,0 if bank else waves*gather,waves*panels if bank else 0)

    def features(self,d,p,bank,cuts):
        x = [v*self.waves(p) for v in d.features(cuts)]
        # Repacking disappears for the bank. Q and Y traffic is common
        # to both layouts, and proportional to the query row count.
        x[1] *= 8*self.dim
        x[3] *= 0 if bank else 8*self.dim
        return (*x,*self.traffic(d,p,bank))

    def reduce(self,d,p,bank,coeff):
        if len(coeff)!=11 or any(not isfinite(v) or v<0 for v in coeff):
            raise ValueError("invalid layout rates")
        a = [v*self.waves(p) for v in coeff[:8]]
        a[1] *= 8*self.dim
        a[3] *= 0 if bank else 8*self.dim
        offset = round(TICKS*sum(x*y for x,y in zip(self.traffic(d,p,bank),coeff[8:])))
        return a,offset

    def cost(self,d,p,bank,cuts,coeff):
        prices,base = self.reduce(d,p,bank,coeff)
        return base+score(d,cuts,prices)

    def candidates(self,d,rates):
        if len(rates)!=2:
            raise ValueError("expected sync and pipeline rates")
        plans = []
        for p,coeff in enumerate(rates):
            if p>=self.workers:
                break
            for bank in (False,True):
                prices,base = self.reduce(d,p,bank,coeff)
                seen = set()
                for kind,solve in (("free",optimize),("equal",regular)):
                    result = solve(d,prices)
                    cuts = result["cuts"]
                    if cuts not in seen:
                        seen.add(cuts)
                        name = ("bank" if bank else "")+kind+str(p)
                        plans.append(dict(name=name,cuts=cuts,pipeline=p,bank=bank,ticks=result["ticks"]+base))
        return sorted(plans,key=lambda x:(x["ticks"],x["name"]))


def uncertainty(pairs):
    """Median absolute log-ratio error across matched calibration plans."""
    errors = [abs(predicted-observed) for predicted,observed in pairs]
    if not errors or not all(map(isfinite,errors)):
        raise ValueError("missing uncertainty samples")
    return median(errors)


def shortlist(plans,tolerance):
    """At most one challenger from a different layout or thread topology."""
    if not plans or not isfinite(tolerance) or tolerance<0:
        raise ValueError("invalid screening parameters")
    best = plans[0]
    for other in plans[1:]:
        if (best["bank"],best["pipeline"])!=(other["bank"],other["pipeline"]):
            if log(max(1,other["ticks"])/max(1,best["ticks"]))<=tolerance:
                return [best,other]
            break
    return [best]


def regular_if_close(d,plans,tolerance):
    """Prefer a regular partition inside the best topology's uncertainty band."""
    if not plans or not isfinite(tolerance) or tolerance<0:
        raise ValueError("invalid uncertainty band")
    best = plans[0]
    for x in plans:
        if (x["bank"],x["pipeline"])!=(best["bank"],best["pipeline"]):
            continue
        if log(max(1,x["ticks"])/max(1,best["ticks"]))>tolerance:
            break
        if tuple(x["cuts"])==d.uniform(x["cuts"][0]):
            return x
    return best
