"""Export and recompute the four-reader diagnostic using only the standard library."""
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median
import sys

KEYS = ["kind","m","k","seed"]
PLAN = ["rank","direct","basis","mac","auto"]
COST = ["prepare_ns","setup_ns","search_ns","calibrate_ns"]
TIMES = [f"t{i}_ns" for i in range(1,16)]
CASES = {("one",32,128),("one",128,4096),("two",128,4096),
         ("mixed",128,4096),("full",128,4096),("mixed",512,512)}
SEEDS = {16519,16573,16603,16649,16703}
COUNTS = {"one":35,"mixed":26,"full":15,"two":20}
VECTOR_CASES = {("two",128,4096),("two",32,1024),("two",256,2048),("full",128,4096)}
VECTOR_SEEDS = {17207,17231,17257,17299,17321}
VECTOR_COUNTS = {"two":45,"full":35}


def require(ok, what):
    if not ok:
        raise ValueError(what)


def write(path, header, data):
    with path.open("w", newline="", encoding="utf8") as f:
        w = csv.writer(f,lineterminator="\n")
        w.writerow(header)
        w.writerows(data)


def read(path):
    with path.open(newline="", encoding="utf8") as f:
        return list(csv.DictReader(f))


def export(dest, raw):
    choices, samples = [], []
    for path in sorted(raw.glob("*.json")):
        r = json.loads(path.read_text())
        key = r["case"]+[r["seed"]]
        choices.append(key+[r[s] for s in PLAN+COST])
        n = r["warmup"]
        require(n == 3 and len(r["rounds"]) == 18, key)
        prices = {k:median(v[n:]) for k,v in r["calibration"].items()}
        for tag in [*sorted(r["candidates"]), "torch", "legacy"]:
            macs = r["candidates"].get(tag, "")
            price = sum(prices[v] for v in tag.split("+")) if macs != "" else ""
            errors = [max(r[s][tag][j] for s in ("errors","post")) for j in (0,1)]
            samples.append(key+[tag,macs,price]+errors+[t[tag] for t in r["rounds"][n:]])
    dest.mkdir(parents=True, exist_ok=True)
    write(dest/"choices.csv", KEYS+PLAN+COST, choices)
    write(dest/"samples.csv", KEYS+["tag","macs_per_row","pilot_sum_ns","fp32","fp64"]+TIMES, samples)


def proportional(kind, tag):
    # For these exact synthetic masks, the only proportional subsets are
    # subsets of 0123 for one, and subsets of 012 for mixed.
    return all(g[0] in ("d","v") or kind=="one" or (kind=="mixed" and "3" not in g)
               for g in tag.split("+"))


def width(kind, tag):
    # Count encoded rows for the synthetic fixtures. Compression is available
    # only for dependent groups. Direct evaluation pays for every output.
    total = 0
    for g in tag.split("+"):
        if g[0] in "dv":
            total += len(g)-1
        elif kind=="one":
            total += 1
        elif kind=="mixed":
            total += 1+int("3" in g)
        elif kind=="two":
            total += 2
        else:
            raise ValueError(g)
    return total


def summary(dest):
    def key(r):
        return (r["kind"], int(r["m"]), int(r["k"])), int(r["seed"])
    rows = read(dest/"choices.csv")
    choices = {key(r):r for r in rows}
    vectors = {s for c,s in choices} == VECTOR_SEEDS
    cases,seeds,counts = (VECTOR_CASES,VECTOR_SEEDS,VECTOR_COUNTS) if vectors else (CASES,SEEDS,COUNTS)
    require(len(rows)==len(choices) and set(choices)=={(c,s) for c in cases for s in seeds},
            "missing or duplicate choice")
    groups = defaultdict(dict)
    for r in read(dest/"samples.csv"):
        k = key(r)
        require(k in choices and r["tag"] not in groups[k], k)
        require(all(0 <= float(r[e]) < 1e-4 for e in ("fp32","fp64")), "error bound")
        times = [int(r[t]) for t in TIMES]
        require(min(times)>0, "time")
        groups[k][r["tag"]] = (median(times), r)
    for case in sorted(cases):
        kind = case[0]
        trials, candidates = [], None
        rank = {"one":1,"mixed":2,"two":2,"full":4}[kind]
        for seed in sorted(seeds):
            c = choices[case,seed]
            require(int(c["rank"])==rank and c["direct"]=="d0123" and
                    c["basis"]==("b0123" if rank<4 else "d0123"), c)
            g = groups[case,seed]
            plans = set(g)-{"torch","legacy"}
            require(len(plans)==counts[kind] and {"torch","legacy"}<=set(g), "candidate count")
            require(candidates is None or plans==candidates, "different plan sets")
            candidates = plans
            for field, metric in (("mac","macs_per_row"),("auto","pilot_sum_ns")):
                costs = {p:int(g[p][1][metric]) for p in plans}
                require(costs[c[field]]==min(costs.values()), "nonoptimal selection")
            # Counterfactual two-pass policy, priced on the same pilot as auto.
            narrow = [p for p in plans if width(kind,p)==rank]
            c["rank_first"] = min(narrow, key=lambda p:(int(g[p][1]["pilot_sum_ns"]),p))
            trials.append((c,{p:t for p,(t,_) in g.items()}))

        def med(fn):
            return median(fn(c,t) for c,t in trials)
        def time(p):
            return med(lambda c,t:t[c.get(p,p)])
        def best(pool):
            return min(pool,key=lambda p:(time(p),p))
        fixed = best(candidates)
        simple = best(p for p in candidates if proportional(kind,p))
        names = ["torch","legacy","direct","basis","mac","auto",fixed,simple,"rank_first"]
        yield [*case,rank,len(candidates),fixed,simple,
               *[f"{time(name)/1e3:.3f}" for name in names],
               f"{med(lambda c,t:min(t[p] for p in candidates))/1e3:.3f}",
               f"{med(lambda c,t:t[c['auto']]/min(t[p] for p in candidates)):.5f}",
               sum(t[c["auto"]]<t[c["direct"]] for c,t in trials),
               sum(t[fixed]<t[simple] for c,t in trials),
               sum(t[c["auto"]]<t[simple] for c,t in trials),
               sum(t[c["auto"]]==min(t[p] for p in candidates) for c,t in trials),
               sum(c["auto"]==c["rank_first"] for c,t in trials),
               *[f"{med(lambda c,t:int(c[k]))/1e6:.4f}" for k in COST]]


def main(dest, raw=None):
    if raw is not None:
        export(dest,raw)
    header = KEYS[:3]+["rank","plans","best_fixed","best_proportional",
                       "torch_us","legacy_us","direct_us","basis_us","mac_us","auto_us",
                       "fixed_us","proportional_us","rank_first_us","oracle_us","median_auto_over_oracle",
                       "auto_wins_direct","fixed_wins_proportional","auto_wins_proportional",
                       "auto_hits_oracle","auto_same_rank_first"]+[x.replace("_ns","_ms") for x in COST]
    rows = list(summary(dest))
    if raw is not None:
        write(dest/"summary.csv", header, rows)
    require(read(dest/"summary.csv")==[dict(zip(header,map(str,r))) for r in rows], "summary")
    print(f"Verified {len(rows)} cases, {len(SEEDS)} seeds, per-plan samples and archived errors.")


if __name__=="__main__":
    main(*(Path(x) for x in sys.argv[1:]))
