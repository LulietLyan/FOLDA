"""Validate archived trials and rebuild the compact paper tables without PyTorch."""
import csv
import io
import json
from pathlib import Path
from statistics import geometric_mean, median
import sys

from protocol import SEEDS, READOUTS, MAIN, SWEEP, GQA, WARM, ROUNDS, PILOT_WARM, PILOT_ROUNDS, TOL
from transfer_cases import SHAPES, PROBE, TARGETS


def require(condition, message):
    if not condition:
        raise ValueError(message)


def output(path, text, export):
    if export:
        path.write_bytes(text.encode("utf-8"))
    else:
        require(path.read_text(encoding="utf8")==text,path.name)


def table(dest, name, header, rows, export):
    data = io.StringIO()
    writer = csv.writer(data,lineterminator="\n")
    writer.writerow(header.split())
    writer.writerows(rows)
    output(dest/name,data.getvalue(),export)


def collect(path, source, key):
    if source is not None:
        items = []
        for folder,platform in source:
            for file in sorted(folder.glob("*.json")):
                row = json.loads(file.read_text(encoding="utf8"))
                if platform:
                    row["platform"] = platform
                items.append(row)
        output(path,"".join(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n" for r in items),True)
    items = [json.loads(s) for s in path.read_text(encoding="utf8").splitlines()]
    result = {key(r):r for r in items}
    require(len(items)==len(result),"duplicate record")
    return result


def verify_run(r, methods, probe=False, nref=2):
    worst = 0
    for check in ("pre","post"):
        require(set(r[check])==methods,check)
        for errors in r[check].values():
            require(len(errors)==nref and all(0<=x<TOL for x in errors),"reference error")
            worst = max(worst,*errors)
    require(len(r["rounds"])==(0 if probe else WARM+ROUNDS),"round count")
    for t in r["rounds"]:
        require(set(t)==methods and all(isinstance(x,int) and x>0 for x in t.values()),"time")
    return worst


def verify_plan(r, count):
    from functools import lru_cache
    costs = {}
    for name,t in r["pilot_ns"].items():
        require(len(t)==PILOT_WARM+PILOT_ROUNDS and min(t)>0,"pilot")
        ids = list(map(int,name[1:]))
        require(ids==sorted(set(ids)) and ids and max(ids)<count,"group")
        costs[name] = (sum(1<<x for x in ids),median(t[PILOT_WARM:]))
    require(sum(k.startswith("d") for k in costs)==(1<<count)-1,"missing direct plan")
    for method in ("independent","folda"):
        valid = {k:v for k,v in costs.items() if method=="folda" or k[0] in "dv"}
        @lru_cache(None)
        def solve(mask):
            return min(cost+solve(mask^sub) for sub,cost in valid.values()
                       if sub & mask == sub) if mask else 0
        plan = r["plans"][method]
        require(sorted(i for k in plan for i in k[1:])==list(map(str,range(count))),"outputs")
        require(sum(valid[k][1] for k in plan)==solve((1<<count)-1),"nonoptimal calibration")
    require(r["same"]==(r["plans"]["independent"]==r["plans"]["folda"]),"reuse")


def times(r):
    result = {k:median(t[k] for t in r["rounds"][WARM:])/1000 for k in r["rounds"][0]}
    if r.get("same"):
        result["folda"] = result["independent"]
    return result


def performance(data, dest, write):
    require(set(data)=={(name,s) for s in SEEDS for name in (*READOUTS,*GQA)},"main coverage")
    for s in SEEDS:
        ref = data["q6",s]
        for name in SWEEP:
            r = data[name,s]
            require(r["input"]==ref["input"] and r["masks"]==ref["masks"][:READOUTS[name][3]],
                    "ablation changed inputs")
    worst = 0
    agg = {}
    for name in (*READOUTS,*GQA):
        rows = [data[name,s] for s in SEEDS]
        require(len({r["input"] for r in rows})==(1 if name in GQA else len(SEEDS)),"input diversity")
        for r in rows:
            keys = {"inductor","folda"} if name in GQA else {"independent","folda"}
            if name in READOUTS:
                _,m,k,q,rank = READOUTS[name]
                require(r["rank"]==rank and len(r["masks"])==q,"rank")
                verify_plan(r,q)
                if r["same"]:
                    keys.remove("folda")
            if name in MAIN:
                keys.update(("torch","inductor"))
            if "inductor" in keys:
                require(r["graphs"]==1 and r["inductor_start_ns"]>0,"Inductor capture")
            worst = max(worst,verify_run(r,keys,nref=3 if name in GQA else 2))
        samples = [times(r) for r in rows]
        agg[name] = {k:median(t[k] for t in samples) for k in samples[0]}
        a = agg[name]
        a["wins"] = sum(t.get("independent",t.get("inductor"))>t["folda"] for t in samples)
        a["ties"] = sum(r["same"] for r in rows)
    main = []
    for name,(_,m,k,q,rank) in MAIN.items():
        a = agg[name]
        main.append([name,m,k,q,rank,*[f"{a[t]:.3f}" for t in ("torch","inductor","independent","folda")],
                     f"{a['independent']/a['folda']:.5f}",a["wins"],a["ties"]])
    table(dest,"performance.csv","case m k readers rank torch_us inductor_us independent_us folda_us gain wins ties",main,write)
    sweep = []
    for name in SWEEP:
        a = agg[name]
        values = [times(data[name,s]) for s in SEEDS]
        sweep.append([READOUTS[name][3],*[f"{fn(t[k] for t in values):.3f}"
                      for k in ("independent","folda") for fn in (median,min,max)],
                      f"{a['independent']/a['folda']:.5f}",a["wins"]])
    table(dest,"ablation.csv","readers independent_us i_min i_max folda_us f_min f_max gain wins",sweep,write)
    real = []
    for name,n in GQA.items():
        a = agg[name]
        real.append([n,f"{a['inductor']:.3f}",f"{a['folda']:.3f}",f"{a['inductor']/a['folda']:.5f}",a["wins"]])
    table(dest,"attention.csv","tokens inductor_us folda_us gain wins",real,write)
    print("Main geometric mean speedups over torch, inductor, independent:",
          *(round(geometric_mean(agg[k][m]/agg[k]["folda"] for k in MAIN),4)
            for m in ("torch","inductor","independent")),"worst error",worst)


def transfer(data,dest,write):
    devices = ("m4","shenchao")
    require(set(data)=={(d,c,s) for d in devices for c in SHAPES for s in (PROBE,*TARGETS)},"device coverage")
    rows, ratios, swaps, regret = [],[],[],[]
    worst = hits = different = 0
    for c in SHAPES:
        modes = {"vectors","direct"}
        if c[0]=="two":
            modes.update(("split","basis"))
        for s in (PROBE,*TARGETS):
            require(data[devices[0],c,s]["sha256"]==data[devices[1],c,s]["sha256"],"device inputs")
        require(len({data["m4",c,s]["sha256"] for s in (PROBE,*TARGETS)})==1+len(TARGETS),"seed reuse")
        chosen, costs = {},{}
        for d in devices:
            probe = data[d,c,PROBE]
            pilot = probe["calibration"]
            require(set(pilot)==modes and all(len(t)==26 and min(t)>0 for t in pilot.values()),"calibration")
            choice = min(pilot,key=lambda k:median(pilot[k][5:]))
            chosen[d] = choice
            for s in (PROBE,*TARGETS):
                r = data[d,c,s]
                require(r["mode"]==choice and bool(r["calibration"])==(s==PROBE),"selection leak")
                worst = max(worst,verify_run(r,modes,probe=s==PROBE))
            values = [times(data[d,c,s]) for s in TARGETS]
            costs[d] = {p:median(v[p] for v in values) for p in modes}
        fixed = min(sorted(modes),key=lambda p:geometric_mean(costs[d][p] for d in devices))
        different += chosen["m4"]!=chosen["shenchao"]
        for d,other in (devices,devices[::-1]):
            t = costs[d]
            local,cross = chosen[d],chosen[other]
            best = min(t.values())
            hits += t[local]==best
            regret.append(t[local]/best)
            ratios.append(t[fixed]/t[local])
            swaps.append(t[cross]/t[local])
            rows.append([*c,d,local,cross,fixed,*[f"{v:.3f}" for v in (t[local],t[cross],t[fixed],best)],
                         f"{t[cross]/t[local]:.5f}",f"{data[d,c,PROBE]['tune_ns']/1e6:.4f}"])
    table(dest,"transfer.csv","family m k device local swapped shared local_us swapped_us shared_us best_us swap_gain probe_ms",rows,write)
    print("Different plans:",different,"best hits:",hits,"worst error:",worst)
    print("Geomean over shared, swapped and local/best:",*(round(geometric_mean(a),5) for a in (ratios,swaps,regret)))


def main(dest, archive=None):
    write = archive is not None
    if write:
        dest.mkdir(parents=True,exist_ok=True)
    source = [(archive/"m4/raw",None)] if write else None
    data = collect(dest/"main.jsonl",source,lambda r:(r["name"],r["seed"]))
    performance(data,dest,write)
    plans = [data[name, seed]["plans"]["folda"] for name in MAIN for seed in SEEDS]
    print("Single-group FOLDA choices in main table:", sum(len(p) == 1 for p in plans), "of", len(plans))
    sources = [(archive/"cross-m4/transfer","m4"),(archive/"cross-linux/transfer","shenchao")] if write else None
    records = collect(dest/"devices.jsonl",sources,lambda r:(r["platform"],tuple(r["case"]),r["seed"]))
    transfer(records,dest,write)


if __name__=="__main__":
    main(*(Path(x) for x in sys.argv[1:]))
