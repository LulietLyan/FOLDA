"""Recompute complete Level 2 tables. Never fill missing or invalid speeds with 1."""
import csv
import json
from pathlib import Path
from statistics import geometric_mean, median, quantiles
import sys

base = Path(__file__).resolve().parent
root = Path(sys.argv[1]).resolve() if len(sys.argv)>1 else base
catalog = json.loads((base/"catalog.json").read_text())["levels"]["2"]
old = {9,12,18,22,28,29,30,33,62,63,64,70,75,76,80,81,84,86,88,94,95,97,98,99}


def write(name, rows):
    if not rows:
        return
    with (root/name).open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def ms(series):
    return median(series)/1e6


def score(runs,name):
    def proc(r,method):
        assert len(r["rounds"])==8
        return median(t[method] for t in r["rounds"][3:])
    def latency(method):
        return ms(proc(r,method) for r in runs)
    torch,value = latency("torch"),latency(name)
    e64,e32 = [max(r["error"][name][key] for r in runs) for key in ("abs64","abs32")]
    success = max(e64,e32)<1e-4
    return dict(route="full" if all(r["build"][name]["full"] for r in runs) else "partial",
        backend=name, status="ok" if success else "numerical_error",
        torch_ms=torch, ms=value, ratio=torch/value,
        wins=sum(proc(r,name)<proc(r,"torch") for r in runs),
        abs64=e64, abs32=e32, torch_abs64=max(r["error"]["torch"]["abs64"] for r in runs),
        prep_ms=ms(r["build"][name]["prepare_ns"] for r in runs),
        first_ms=ms(r["first"][name] for r in runs),torch_first_ms=ms(r["first"]["torch"] for r in runs),
        reason="" if success else "+".join(a for a,b in [("FP64",e64),("PyTorch",e32)] if b>=1e-4))


def group(name,rows):
    valid = [r for r in rows if r["status"]=="ok"]
    ratios = [r["ratio"] for r in valid]
    win = sum(x>1 for x in ratios)
    all_times = [r["ratio"] for r in rows if "ratio" in r]
    d = dict(group=name,total=len(rows),full=sum(r["route"]=="full" for r in rows),
        partial=sum(r["route"]=="partial" for r in rows),replayed=sum(r["status"]=="replayed" for r in rows),
        strict=len(valid),failed=sum(r["status"] not in ("replayed","ok","missing") for r in rows),
        missing=sum(r["status"]=="missing" for r in rows),faster=win,
        win_fraction=win/len(rows),wins_all_seeds=sum(r["wins"]==3 for r in valid),
        gmean_valid=geometric_mean(ratios) if ratios else None,
        gmean_timed=geometric_mean(all_times) if all_times else None)
    if ratios:
        q=quantiles(ratios,n=10,method="inclusive") if len(ratios)>1 else ratios*9
        d.update(min=min(ratios),p10=q[0],p50=median(ratios),p90=q[8],max=max(ratios))
    return d


def level2():
    summary,controls,decomp=[],[],[]
    for item in catalog:
        i=item["id"]
        conv=item["family"].startswith("Conv")
        row=dict(id=i,source=item["file"],family=item["family"],v1=int(i in old),
                 route="unmeasured",status="missing")
        runs=[]
        for seed in ([127,331] if conv else [127,331,659]):
            path=root/("conv" if conv else "main")/"raw"/f"2-{i:03}-{seed}.json"
            if not path.exists():
                break
            r=json.loads(path.read_text())
            assert (r["level"],r["id"],r["seed"],r["family"])==("2",i,seed,item["family"])
            runs.append(r)
            if "decomposition" in r:
                decomp.append(dict(seed=seed,**r["decomposition"]))
        row["runs"]=len(runs)
        row["fx"]=("direct" if bool(runs) and all("graph" in r for r in runs)
                   else "cpu" if (root/"pool"/"raw"/f"trace-{i}.txt").exists() else "ast_only")
        if len(runs)==(2 if conv else 3):
            failure=next((r for r in runs if r["status"] not in ("replayed","ok") and "rounds" not in r),None)
            if failure:
                row.update(status=failure["status"],route=failure["route"],reason=failure.get("reason",""))
            elif all(r["status"]=="replayed" for r in runs):
                row.update(status="replayed",route="fallback",backend="torch",
                           torch_ms=ms(median(r["torch_ns"]) for r in runs),
                           torch_first_ms=ms(r["first_ns"] for r in runs))
            else:
                r=runs[0]
                assert len({x["pid"] for x in runs})==3
                assert all(x["region"]==r["region"] and x["backend"]==r["backend"] for x in runs)
                row.update(score(runs,r["backend"]))
                row["transform"]=r["region"]["reduction"] or ("pointwise" if r["region"]["terms"] else "bias")
                if "sme" in r["build"]:
                    controls.append(dict(id=i,**score(runs,"sme")))
        summary.append(row)
    assert len(summary)==100 and len(old)==24
    selections=dict(level2=summary,v1_24=[r for r in summary if r["v1"]],
        dense=[r for r in summary if not r["family"].startswith("Conv")],
        dense_no_contract=[r for r in summary if r.get("backend")=="accelerate"],
        control_sme=controls)
    for col in ("family","transform"):
        for key in sorted({r[col] for r in summary if col in r}):
            selections[key]=[r for r in summary if r.get(col)==key]
    groups=[group(key,rows) for key,rows in selections.items() if rows]
    write("summary.csv",summary)
    for r in controls:
        base_ms=summary[r["id"]-1]["ms"]
        r.update(accelerate_ms=base_ms,vs_accelerate=base_ms/r["ms"])
    write("controls.csv",controls)
    write("groups.csv",groups)
    write("errors18.csv",decomp)
    write("failures.csv",[r for r in summary if r["status"] not in ("replayed","ok")])
    print(groups[0])
    pool=[]
    for row in summary:
        i=row["id"]
        files=[root/"pool"/"raw"/f"pool-{i}-{s}.json" for s in (127,331)]
        if not any(p.exists() for p in files):
            continue
        data=[json.loads(p.read_text()) for p in files if p.exists()]
        if len(data)<2 or any(d["status"]!="ok" for d in data):
            pool.append(dict(id=i,status=",".join(d["status"] for d in data)))
            continue
        assert len(set(d["pid"] for d in data))==2
        t=ms(median(d["rounds"][3:]) for d in data)
        pool.append(dict(id=i,status="ok",regions=len(data[0]["plan"]["boxes"]),
                    reference_ms=row["torch_ms"],ms=t, ratio=row["torch_ms"]/t,
                    prep_ms=ms(d["prepare_ns"] for d in data),first_ms=ms(d["first_ns"] for d in data),
                    check_ms=ms(d["reference_ns"] for d in data),
                    abs64=max(d["error"]["abs64"] for d in data),
                    abs32=max(d["error"]["abs32"] for d in data)))
    for item in pool:
        files=[root/"matched"/"raw"/f"matched-{item['id']}-{s}.json" for s in (211,463,907)]
        if not all(p.exists() for p in files):
            continue
        data=[json.loads(p.read_text()) for p in files]
        assert len({d["pid"] for d in data})==3 and max(max(d["errors"]) for d in data)<1e-4
        def latency(method):
            return ms(median(t[method] for t in d["rounds"][3:]) for d in data)
        item.update(accelerate_ms=latency("accelerate"),native_ms=latency("native"),
                    vs_accelerate=latency("accelerate")/latency("native"))
    write("spatial.csv",pool)


def gemm():
    rows=[]
    for stage,seeds in [("screen",[53]),("verify",[211,463,907]),("accel",[211,463,907])]:
        paths=[root/stage/"raw"/f"probe-{s}.json" for s in seeds]
        if not all(p.exists() for p in paths):
            continue
        records=[json.loads(p.read_text()) for p in paths]
        assert [r["seed"] for r in records]==seeds
        for method in records[0]["rounds"][0]:
            if method in ("torch","linear"):
                continue
            times=[ms(t[method] for t in r["rounds"][3:]) for r in records]
            errors=[max(r["results"][method]) for r in records]
            assert max(errors)<1e-4
            baseline=median(ms(t["accelerate"] for t in r["rounds"][3:]) for r in records)
            rows.append(dict(stage=stage,method=method,ms=median(times),vs_accelerate=baseline/median(times),
                        max_abs=max(errors),process_ms="|".join(map(str,times))))
    write("gemm.csv",rows)


if __name__=="__main__":
    level2()
    gemm()
