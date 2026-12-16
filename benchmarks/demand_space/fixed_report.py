"""Verify locked schedules, input identity and selection before comparing time."""
from collections import Counter
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from statistics import geometric_mean, median
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"benchmarks/paper"))
from protocol import READOUTS, MAIN, SEEDS, WARM, ROUNDS, TOL
from report import require, collect, table

DEST = ROOT/"results/demand_space"
NAMES = (*READOUTS,"D18","D51")
KEYS = ("old","cpu","unpacked","sme2","pack2","auto","oracle")


def originals():
    for line in (ROOT/"paper/data/main.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r["name"] in READOUTS:
            yield (r["name"],r["seed"]),r
    for line in (ROOT/"results/kernelbench/derived.jsonl").read_text().splitlines():
        r = json.loads(line)
        yield ("D"+str(r["id"]),r["seed"]),r


def verify(r,ref):
    name,plan,masks = r["name"],r["plan"],r["masks"]
    require(plan==ref["plans"]["folda"] and r["rank"]==ref["rank"],"changed plan")
    require(r["fixture"]==ref.get("input",ref.get("inputs")) and masks==ref.get("masks",[]),"fixture")
    m,k = r["shape"]
    require([m,k]==(list(READOUTS[name][1:3]) if name in READOUTS else ref["shape"]),"shape")
    coeff = r["coefficients"]
    require(len(coeff)==len(plan),"group count")
    for a,b in zip(coeff,plan):
        require(a["ids"]==list(map(int,b[1:])) and len(bytes.fromhex(a["sha256"]))==32,"coefficients")
        require(a["r"]==(r["rank"] if b[0] in "bs" else len(a["ids"])),"width")
    expected = {"old","neon1","neon2","sme1","sme2"}
    expected.update(f"pack{b}" for b in (2,4,8) if k%32==0 and m%b==0 and
                    max(a["r"] for a in coeff)*b<=16)
    cal = r["samples"]
    require(cal.keys()==expected and all(len(v)==26 and all(type(t) is int and t>0 for t in v)
                                       for v in cal.values()),"pilot")
    require(len(r["forward"])==WARM+ROUNDS and all(v.keys()==expected and
            all(type(t) is int and t>0 for t in v.values()) for v in r["forward"]),"forward")
    require(r["lower_ns"]>0 and r["calibration_ns"]>0,"added cost")
    for stage in ("pre","post"):
        require(r[stage].keys()==expected,"checks")
        for a,b in r[stage].values():
            require(0<=b<TOL and 0<=a<float("inf") and (a<TOL)==(name!="D18"),"qualification")
    def best(prefix):
        return min((key for key in cal if key.startswith(prefix)),key=lambda key:median(cal[key][5:]))
    require(best("")==r["auto"],"selected plan")
    t = {key:median(a[key] for a in r["forward"][WARM:]) for key in cal}
    t.update(cpu=t[best(("old","neon"))],unpacked=t[best(("old","neon","sme"))],
             auto=t[r["auto"]],oracle=min(t.values()))
    return t


def holdout(source,ref):
    if source:
        for line in (source/"holdout.sha256").read_text().splitlines():
            digest,path = line.split()
            buf = ((source if path.startswith("holdout/") else ROOT)/path).read_bytes()
            require(sha256(buf.replace(b"\\r\\n",b"\\n")).hexdigest()==digest,path)
    records = collect(DEST/"fixed_holdout.jsonl",[(source/"holdout",None)] if source else None,
                      lambda r:(r["name"],r["seed"]))
    seeds = (19603,19609,19661)
    require(set(records)=={(n,s) for n in MAIN for s in seeds},"holdout coverage")
    rows,gains = [],[]
    for n,(_,m,k,q,rank) in MAIN.items():
        times,costs,cross,errors = [],[],[],[]
        for s in seeds:
            r = records[n,s]
            v = r["validation"]
            require(v["status"]=="validated" and v["plan"]=="pack2","unqualified holdout")
            require([m,k]==r["shape"] and rank==r["rank"] and
                    all(ref[n,t]["plans"]["folda"]==r["plan"] for t in SEEDS),"holdout plan")
            require(len(r["masks"])==q and len(bytes.fromhex(r["fixture"]))==32 and
                    r["fixture"] not in {ref[n,t]["input"] for t in SEEDS},"holdout input")
            a, = r["coefficients"]
            require(a["ids"]==list(range(q)) and a["r"]==rank and
                    len(bytes.fromhex(a["sha256"]))==32,"holdout coefficients")
            errors.extend([v["fp32"],v["fp64"]])
            methods = {"old","pack2"}
            for stage in ("pre","post"):
                require(r[stage].keys()==methods,"holdout checks")
                for fp32,fp64 in r[stage].values():
                    errors.extend([fp32,fp64])
            require(all(0<=e<TOL for e in errors),"holdout tolerance")
            require(len(r["forward"])==WARM+ROUNDS and all(
                d.keys()==methods and all(type(x) is int and x>0 for x in d.values())
                for d in r["forward"]),"holdout samples")
            a,b = [median(d[key] for d in r["forward"][WARM:]) for key in ("old","pack2")]
            p = r["startup_ns"]
            require(p>0,"startup")
            times.append((a,b))
            costs.append(p)
            if a>b:
                cross.append(ceil(p/(a-b)))
        old,new = map(median,zip(*times))
        gains.append(old/new)
        rows.append([n,f"{old/1e3:.3f}",f"{new/1e3:.3f}",f"{old/new:.5f}",
            f"{median(costs)/1e6:.3f}",median(cross) if len(cross)==len(seeds) else "",
            len(cross),f"{max(errors):.9g}"])
    table(DEST,"fixed_holdout.csv","name old_us pack2_us gain startup_ms break_even wins max_error",
          rows,bool(source))
    print("M4 fixed fresh seeds",round(geometric_mean(gains),5))


def layout_control(source,data):
    if source:
        for line in (source/"layout.sha256").read_text().splitlines():
            digest,path = line.split()
            file = (source if path.startswith("layout/") or path.endswith(".s") else ROOT)/path
            require(sha256(file.read_bytes().replace(b"\\r\\n",b"\\n")).hexdigest()==digest,path)
    records = collect(DEST/"fixed_layout.jsonl",[(source/"layout",None)] if source else None,
                      lambda r:(r["name"],r["seed"]))
    require(set(records)=={(n,s) for n in MAIN for s in SEEDS},"layout coverage")
    rows,gains = [],[]
    for n in MAIN:
        times = []
        for s in SEEDS:
            r = records[n,s]
            require(all(r[k]==data[n,s][k] for k in ("plan","rank","shape","fixture","masks","coefficients")),
                    "layout replay")
            methods = {"row2","pack2"}
            for stage in ("pre","post"):
                require(r[stage].keys()==methods and all(len(v)==2 and all(0<=x<TOL for x in v)
                        for v in r[stage].values()),"layout checks")
            require(len(r["forward"])==WARM+ROUNDS and all(d.keys()==methods and
                    all(type(x) is int and x>0 for x in d.values()) for d in r["forward"]),"layout samples")
            times.append([median(d[key] for d in r["forward"][WARM:]) for key in ("row2","pack2")])
        a,b = map(median,zip(*times))
        gains.append(a/b)
        rows.append([n,MAIN[n][-1],f"{a/1e3:.3f}",f"{b/1e3:.3f}",f"{a/b:.5f}",sum(x>y for x,y in times)])
    table(DEST,"fixed_layout.csv","name rank row2_us pack2_us ratio wins",rows,bool(source))
    print("M4 paired addresses",round(geometric_mean(gains),5))


def main(source=None):
    if source:
        for line in (source/"fixed.sha256").read_text().splitlines():
            digest,path = line.split()
            if path=="fixed.dylib":
                continue
            archive = source/"src"/path
            file = (source if path.startswith("fixed/") or path.endswith(".s") else ROOT)/path
            buf = (archive if archive.is_file() else file).read_bytes()
            require(sha256(buf.replace(b"\r\n",b"\n")).hexdigest()==digest,path)
    data = collect(DEST/"fixed.jsonl",[(source/"fixed",None)] if source else None,
                   lambda r:(r["name"],r["seed"]))
    ref = dict(originals())
    holdout(source,ref)
    layout_control(source,data)
    require(data.keys()==ref.keys()=={(n,s) for n in NAMES for s in
            (SEEDS if n in READOUTS else (127,331,659))},"coverage")
    trials = {k:verify(r,ref[k]) for k,r in data.items()}
    rows,ratios = [],{}
    for n in NAMES:
        keys = [k for k in data if k[0]==n]
        valid = n!="D18"
        mid = {key:median(trials[k][key] for k in keys) for key in KEYS}
        errors = [max(e[j] for k in keys for w in ("pre","post") for e in data[k][w].values())
                  for j in range(2)]
        costs = [data[k]["lower_ns"]+data[k]["calibration_ns"] for k in keys]
        savings = [trials[k]["old"]-trials[k]["auto"] for k in keys]
        b = [ceil(p/d) for p,d in zip(costs,savings) if d>0]
        if valid:
            ratios[n] = {key:mid[key]/mid["auto"] for key in KEYS}
        choices = Counter(data[k]["auto"] for k in keys)
        rows.append([n,len(keys),int(valid),*(f"{e:.9g}" for e in errors),
            *([f"{mid[key]/1e3:.3f}" for key in KEYS] if valid else [""]*len(KEYS)),
            *([f"{ratios[n][key]:.5f}" for key in KEYS[:5]] if valid else [""]*5),
            f"{median(costs)/1e6:.3f}",median(b) if valid and len(b)==len(keys) else "",
            sum(x>0 for x in savings) if valid else "",
            sum(trials[k]["auto"]==trials[k]["oracle"] for k in keys) if valid else "",
            " ".join(f"{key}={v}" for key,v in sorted(choices.items()))])
    header = ("name seeds pass max_fp32 max_fp64 "+" ".join(k+"_us" for k in KEYS)+" "+
              " ".join(k+"_over_auto" for k in KEYS[:5])+
              " added_ms partial_break_even wins oracle_hits choices")
    table(DEST,"fixed.csv",header,rows,bool(source))
    for key in KEYS:
        print("M4 fixed",key,round(geometric_mean(ratios[n][key] for n in MAIN),5))


if __name__=="__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else None)
