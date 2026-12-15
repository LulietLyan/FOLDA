"""Recompute audit, derived, standalone deployment and local GQA tables."""
import csv
import json
from functools import lru_cache
from pathlib import Path
from statistics import median, geometric_mean
import sys

from protocol import MAIN, SEEDS, GQA, TOL, WARM, ROUNDS, PILOT_WARM, PILOT_ROUNDS
from report import collect, require, table, times, verify_plan, verify_run

ROOT = Path(__file__).resolve().parents[2]
KB = ROOT/"results/kernelbench"
DATA = ROOT/"paper/data"
METHODS = ("independent", "folda")


def crossover(pb, pf, tb, tf):
    """Inclusive positive invocation interval for T_F <= T_B. None means no end."""
    extra, saved = pf-pb, tb-tf
    if saved > 0:
        return max(1, -(-extra//saved)), None
    if saved == 0:
        return (1, None) if extra <= 0 else (None, None)
    last = extra//saved
    return (1, last) if last >= 1 else (None, None)


def coverage():
    tasks = json.loads((ROOT/"benchmarks/kernelbench/catalog.json").read_text())["levels"]["2"]
    with (KB/"demands.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    require(len(tasks)==len(rows)==100, "suite size")
    for t,r in zip(tasks,rows):
        require((t["id"],t["sha256"],t["family"])==(int(r["id"]),r["sha256"],r["family"]), "catalog")
        require(r["trace"]==r["fallback"]=="1" and
                all(r[k]=="0" for k in ("eligible","shared","executed","passed")), "joint coverage")
        match = str(int(t["id"] in (18,51)))
        require(r["readers"]==r["matched"]==match and r["rank"]==("1" if match=="1" else ""), "match")
        expected = "single_reduction" if match=="1" else (
            "unsupported_use" if int(r["linear"]) else "no_direct_linear")
        require(r["reason"]==expected,"reason")
    require(sum(int(r["linear"]) for r in rows)==36,"roots")
    return {t["id"]:t["sha256"] for t in tasks}


def derived(root):
    source = coverage()
    data = collect(KB/"derived.jsonl", [(root/"m4/derived",None)] if root else None,
                   lambda r:(r["id"],r["seed"]))
    seeds = (127,331,659)
    require(set(data)=={(i,s) for i in (18,51) for s in seeds},"derived")
    rows = []
    for task in (18,51):
        records = [data[task,s] for s in seeds]
        errors = []
        for r in records:
            require(r["source"]==source[task] and r["graphs"]>=1 and 2<=r["rank"]<=4,"lineage")
            r["same"] = r["plans"]["independent"]==r["plans"]["folda"]
            verify_plan(r,4)
            keys = {"torch","inductor","independent"} | (set() if r["same"] else {"folda"})
            require(len(r["rounds"])==WARM+ROUNDS and
                    all(set(t)==keys and min(t.values())>0 for t in r["rounds"]),"timing")
            for stage in ("pre","post"):
                require(set(r[stage])==keys,"derived checks")
                for values in r[stage].values():
                    require(len(values)==2 and all(0<=x<float("inf") for x in values),"derived errors")
                    errors.append(values)
        methods = ("torch","inductor",*METHODS)
        t = [median(times(r)[k] for r in records) for k in methods]
        peaks = [max(v) for v in zip(*errors)]
        if task==18:
            gaps = [r["pre"]["torch"][1] for r in records]
            require([x>2*TOL for x in gaps]==[False,True,True],"reference gap")
            require(all(max(r["pre"]["independent"])>=TOL for r in records),"D18 failures")
        ok = max(peaks)<TOL
        rows.append([task,"|".join(str(r["rank"]) for r in records),*peaks,ok,*t,
                     *[round(v/t[-1],5) if ok else "" for v in t[:-1]]])
    table(KB,"derived.csv","parent ranks max32 max64 passed torch_us inductor_us independent_us folda_us vs_torch vs_inductor vs_independent",rows,bool(root))
    print("Derived (separate population)",rows)
    proof = collect(KB/"proof.jsonl", [(root/"m4/proof",None)] if root else None,
                    lambda r:(r["id"],r["seed"]))
    require(proof.keys()==data.keys(),"proof coverage")
    modes = ("direct","vectors","basis","split")
    for key,v in proof.items():
        require(v["inputs"]==data[key]["inputs"] and v["product"]==data[key]["rank"],"paired proof")
        require(v["masks"]==2 and v["decoder"]==[["1","0"],["0","1"],["1","1"],["1","-1"]],"mask decoder")
        require(len(v["rounds"])==WARM+ROUNDS and all(set(t)==set(modes) and min(t.values())>0
                for t in v["rounds"]),"forced modes")
    forced = []
    for task in (18,51):
        records = [proof[task,s] for s in seeds]
        for k in modes:
            pair = [v[c][k] for v in records for c in ("pre","post")]
            require(all(len(a)==2 and all(0<=x<float("inf") for x in a) for a in pair),"proof errors")
            peaks = [max(x) for x in zip(*pair)]
            forced.append([task,k,median(times(v)[k] for v in records),*peaks,max(peaks)<TOL])
    table(KB,"proof.csv","parent mode median_us max32 max64 passed",forced,bool(root))


def audit_price(rec, q, share):
    costs = {}
    for name, seq in rec["pilot"].items():
        require(len(seq)==PILOT_WARM+PILOT_ROUNDS and min(seq)>0,"pilot times")
        require(name[0] in ("dbvs" if share else "dv"),"independent mode")
        ids = list(map(int,name[1:]))
        require(ids==sorted(set(ids)) and ids and max(ids)<q,"subset")
        costs[name] = sum(1<<i for i in ids),median(seq[PILOT_WARM:])
    require(sum(k.startswith("d") for k in costs)==2**q-1 and
            sum(k.startswith("v") for k in costs)==2**q-1-q,"direct coverage")
    @lru_cache(None)
    def best(mask):
        return min(t+best(mask^s) for s,t in costs.values() if s&mask==s) if mask else 0
    require(sorted(c for p in rec["plan"] for c in p[1:])==list(map(str,range(q))),"partition")
    require(sum(costs[k][1] for k in rec["plan"])==best(2**q-1),"price")
    require(rec["total"]>=sum(rec["stages"].values()) and min(rec["stages"].values())>0,"phases")


def standalone(root, pair=False):
    devices = ("m4","arm")
    cases = {k:("two",128,4096,4,r) for k,r in (("original",4),("constrained",2))} if pair else MAIN
    study = "projection" if pair else "standalone"
    data = collect(DATA/(study+".jsonl"),[(root/d/study,d) for d in devices] if root else None,
                   lambda r:(r["platform"],r["name"],r["seed"]))
    require(len(data)==2*len(cases)*len(SEEDS),"standalone coverage")
    if pair:
        for seed in SEEDS:
            require(len({data[d,name,seed]["common"] for d in devices for name in cases})==1,"paired masks and inputs")
            for d in devices:
                require(all(data[d,name,seed]["mask_rank"]==4 for name in cases),"mask rank")
                require(len({data[d,name,seed]["sha256"] for name in cases})==2,"projection must change")
    for name in cases:
        for seed in SEEDS:
            hashes = [data[d,name,seed]["sha256"] for d in devices]
            require(len(hashes[0])==64 and hashes[0]==hashes[1],"different fixture bytes")
    rows, costs, cumulative = [], [], []
    phases = "trace analysis weights rewrite index init factor generate calibrate solve install".split()
    for d in devices:
        ratios = []
        for name,(_,m,k,q,r) in cases.items():
            group = [data[d,name,s] for s in SEEDS]
            worst = 0
            for rec in group:
                require(rec["folda"]["rank"]==r and rec["independent"]["rank"] is None,"exact rank")
                rec["same"] = rec["independent"]["plan"]==rec["folda"]["plan"]
                keys = {"independent"} if rec["same"] else set(METHODS)
                worst = max(worst,verify_run(rec,keys))
                for key in METHODS:
                    audit_price(rec[key],q,key=="folda")
            prep, latency = [], []
            for key in METHODS:
                def stage(phase):
                    return median(v[key]["stages"].get(phase,0) for v in group)/1e6
                t = [round(times(v)[key]*1000) for v in group]
                latency.append(median(t))
                prep.append(median(v[key]["total"] for v in group))
                costs.append([d,name,key,*map(stage,phases),prep[-1]/1e6,latency[-1]/1e3,
                              min(t)/1e3,max(t)/1e3,8*m*k,4*m*q,
                              median(v[key]["parameters"] for v in group)])
            ratios.append(latency[0]/latency[1])
            lo,hi = crossover(*prep,*latency)
            paired = [times(v)["independent"]/times(v)["folda"] for v in group]
            rows.append([d,name,*[v/1e3 for v in latency],round(ratios[-1],5),
                         round(geometric_mean(paired),5),sum(v>1 for v in paired),
                         sum(v["same"] for v in group),worst,lo,hi])
            for n in (1,100,1000,10000,100000):
                total = [(p+n*t)/1e6 for p,t in zip(prep,latency)]
                cumulative.append([d,name,n,*total,round(total[0]/total[1],6)])
        if not pair:
            print(d,"standalone ratio geomean",geometric_mean(ratios))
    table(DATA,study+".csv","device case independent_us folda_us gain paired_gmean wins same max_abs first_le last_le",rows,bool(root))
    if pair:
        return
    table(DATA,"costs.csv","device case method "+" ".join(p+"_ms" for p in phases)+
          " total_ms steady_us min_us max_us cast_bytes output_bytes buffer_bytes",costs,bool(root))
    table(DATA,"cumulative.csv","device case calls independent_ms folda_ms gain",cumulative,bool(root))


def gqa(root):
    data = collect(DATA/"local8.jsonl",[(root/"local8/raw",None)] if root else None,
                   lambda r:(r["name"],r["seed"]))
    require(len(data)==10,"local GQA")
    rows = []
    for name,n in GQA.items():
        records = [data[name,s] for s in SEEDS]
        require(len({r["input"] for r in records})==1 and all(r["graphs"]>=1 for r in records),"inputs")
        error = max(verify_run(r,{"inductor","folda"},nref=3) for r in records)
        a,b = (median(times(r)[k] for r in records) for k in ("inductor","folda"))
        rows.append([n,a,b,round(a/b,5),error,median(r["native"]["work_bytes"] for r in records)])
    table(DATA,"local8.csv","tokens inductor_us folda_us gain max_abs work_bytes",rows,bool(root))
    print("8B single group", rows)


if __name__ == "__main__":
    archive = Path(sys.argv[1]) if len(sys.argv)>1 else None
    derived(archive)
    standalone(archive)
    standalone(archive,pair=True)
    gqa(archive)
