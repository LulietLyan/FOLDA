"""Recompute from raw timings. Each contiguous text block contributes one median."""
import csv
import json
import math
from pathlib import Path
from statistics import median
import sys


def save(path, rows):
    with path.open("w",newline="",encoding="utf8") as f:
        writer = csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def checked(test):
    pre = max(sum(test["prefix"],[]))
    enc = max(test.get("encoder",[0.]))
    return pre<1.e-4 and enc<1.e-4


def time(row,stage,method):
    return median(t for _,k,t,_ in row[stage] if k==method)


def paired(row,stage,base,method):
    per = {i:t for i,k,t,_ in row[stage] if k==method}
    return median(1-per[i]/t for i,k,t,_ in row[stage] if k==base)


def save_group(batch,tag,n,raw,summary,detail,policies):
    inputs = sorted(raw.glob(f"{tag}_*_{n}.json"))
    assert len(inputs)==6
    base = "compose" if tag=="albert" else "direct"
    config = json.loads((raw/(tag+".json")).read_text())
    rows = [json.loads(p.read_text()) for p in inputs]
    main = batch=="mainM4"
    cal = rows[0] if main else None
    if main:
        assert cal["seed"]==2017
        rows = rows[1:]
    def values(field):
        return [field(r) for r in rows]

    methods = list(config)+(["eager"] if main else [])
    for name in methods:
        settings = config.get(name,dict(setup=0,static=0))
        samples = [x for r in rows for x in r["checks"] if x["method"]==name]
        encoder = [x for x in samples if "encoder" in x]
        assert len(samples)==len(rows)*(8 if main else 48) and len(encoder)==len(rows)*8
        prefix = values(lambda r:time(r,"prefix",name))
        end = values(lambda r:time(r,"encoder",name))
        delta = values(lambda r:time(r,"prefix",base)-time(r,"prefix",name))
        pp = values(lambda r:paired(r,"prefix",base,name))
        pe = values(lambda r:paired(r,"encoder",base,name))
        diff = settings["setup"]-config[base]["setup"]
        summary.append(dict(batch=batch,tag=tag,n=n,method=name,baseline=base,blocks=len(rows),
                            prefix_us=median(prefix),prefix_gain=median(pp),prefix_wins=sum(x>0 for x in pp),
                            prefix_min=min(pp),prefix_max=max(pp),
                            encoder_us=median(end),encoder_gain=median(pe),encoder_wins=sum(x>0 for x in pe),
                            encoder_min=min(pe),encoder_max=max(pe),hit=median(values(lambda r:r["hit"])),
                            n_prefix=len(samples),bad_prefix=sum(max(sum(x["prefix"],[]))>=1.e-4 for x in samples),
                            n_end=len(encoder),bad_end=sum(not checked(x) for x in encoder),
                            prefix32=max(max(x["prefix"][0]) for x in samples),
                            prefix64=max(max(x["prefix"][1]) for x in samples),
                            encoder32=max(x["encoder"][0] for x in encoder),
                            encoder64=max(x["encoder"][1] for x in encoder),
                            ref_gap=max(x["ref_gap"] for x in encoder),
                            ref_conflict=sum(x["ref_gap"]>=2.e-4 for x in encoder),
                            setup_us=settings["setup"],payload_bytes=settings["static"],
                            payback=math.ceil(max(diff,0)/median(delta)) if median(delta)>0 else ""))
        for j,r in enumerate(rows):
            subset = [x for x in r["checks"] if x["method"]==name]
            detail.append(dict(batch=batch,tag=tag,n=n,seed=r["seed"],method=name,prefix_us=prefix[j],
                               encoder_us=end[j],gain_prefix=pp[j],gain_encoder=pe[j],
                               failures=sum(not checked(x) for x in subset)))
    if main:
        for r in rows:
            costs = {k:time(r,"prefix",k) for k in config
                     if all(checked(x) for x in r["checks"] if x["method"]==k)}
            for budget,choice in r["policy"].items():
                assert choice==cal["policy"][budget]
                objective = {k:t+config[k]["setup"]/float(budget) for k,t in costs.items()}
                best = min(objective,key=objective.get) if objective else None
                valid = choice in costs
                search = sum(x["setup"] for x in config.values())+cal["bench_us"]+cal["verify_us"]+cal["selection_us"]
                policies.append(dict(tag=tag,n=n,seed=r["seed"],requests=budget,chosen=choice or "",
                                     passed=valid,oracle=best or "",oracle_us=objective.get(best,""),
                                     chosen_us=objective.get(choice,""),
                                     gap=objective[choice]/objective[best]-1 if valid else "",
                                     selector_us=cal["selection_us"],cal_check_us=cal["verify_us"],
                                     cal_bench_us=cal["bench_us"],one_setup_each_plus_cal_us=search))


def main(root):
    summary,detail,policies=[],[],[]
    for batch,lengths in (("mainM4",[32,128,512]),("streamM4",[64,256])):
        raw=root/batch/"raw"
        if not raw.exists():
            continue
        for tag in ("tiny","mini","albert"):
            for n in lengths:
                save_group(batch,tag,n,raw,summary,detail,policies)
    save(root/"summary.csv",summary)
    save(root/"blocks.csv",detail)
    save(root/"policy.csv",policies)
    for r in summary:
        if r["method"]=="full":
            print(r["tag"],r["n"],"prefix %.2f %+5.1f%%"% (r["prefix_us"],100*r["prefix_gain"]),
                  r["prefix_wins"],"encoder %.2f %+5.2f%%"%(r["encoder_us"],100*r["encoder_gain"]),
                  r["encoder_wins"],"failed",r["bad_end"],"conflict",r["ref_conflict"],"payback",r["payback"])


if __name__=="__main__":
    main(Path(sys.argv[1]))
