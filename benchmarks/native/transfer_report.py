"""Recompute decisions, reference coverage, gaps and amortization from recorded samples."""
import csv
import gzip
from hashlib import sha256
import io
import json
from math import ceil,isclose
from pathlib import Path
from statistics import median
import sys

from range_report import DEST,check,manifest,timings,train
from transfer_policy import (TRAIN,TEST,probes,domain,legacy,compile_plans,fit_profile,
                             catalog,winner)
from transfer_export import SOURCE,policy,controls,emit
from transfer_holdout import LENGTHS,decisions,candidates


def collect(base):
    path = base/"sweep"
    names = ["prior","training","predicted","trials","holdout",*map(str,TEST+LENGTHS)]
    data = {key:json.loads((path/(key+".json")).read_bytes()) for key in names}
    if (path/"repeat.sha256").is_file():
        data["repeat"] = {str(n):json.loads((path/f"repeat{n}.json").read_bytes()) for n in LENGTHS}
        data["repeat_manifest"] = {name:digest for digest,name in (line.split() for line in
                                  (path/"repeat.sha256").read_text().splitlines())}
    data["manifest"] = manifest(path)
    data["second"] = {name:digest for digest,name in (line.split() for line in
                      (path/"holdout.sha256").read_text().splitlines())}
    for name in ("deps","job.log","holdout.log"):
        text = (path/name).read_text()
        if name=="deps":
            check(not any(w in text.lower() for w in ("blas","accelerate","vdsp","sgemm","dgemm")),"linkage")
            data["deps"] = sha256(text.encode()).hexdigest()
        else:
            data[name] = [s for s in text.splitlines() if s.startswith(("pid ","clang version ",
                          "Apple clang version ","ProductVersion:","Vendor ID:","CPU(s):","Python "))]
    e = base/"engine"
    deps = (e/"native.deps").read_text().lower()
    check("folda_rectangle" in deps and not any(w in deps for w in ("cblas","vdsp","vvexpf","accelerate")),"native")
    linked = (e/"blas").read_text()
    if (e/"bindings").exists():
        check("libopenblas" in linked and "cblas_sgemm" in (e/"bindings").read_text(),"upstream BLAS")
    else:
        check("Accelerate" in linked,"upstream Accelerate")
    app = dict(manifest=manifest(e),policy=json.loads((e/"policy.json").read_bytes()),
               deps=sha256(deps.encode()).hexdigest())
    for label in ("samples","requests","recheck"):
        if (e/(label+".csv")).is_file():
            app[label] = list(csv.DictReader((e/(label+".csv")).read_text().splitlines()))
    data["app"] = app
    return data


def gap(y,k):
    return round(100*(y[k]/min(y.values())-1),5)


def same(a,b):
    return json.loads(json.dumps(a))==b


def verify(device,data,tables):
    train_data = data["training"]
    profile = train_data["profile"]
    tile = profile["tile"]
    check(set(TRAIN).isdisjoint(TEST+LENGTHS) and set(TEST).isdisjoint(LENGTHS),"overlapping splits")
    check(data["second"]["sweep/training.json"]==sha256(json.dumps(train_data,
          separators=(",",":")).encode()).hexdigest(),"different holdout calibration")
    check([r["n"] for r in train_data["rows"]]==list(TRAIN),"training coverage")
    for r in train_data["rows"]:
        n = r["n"]
        timings(r,[x["name"] for x in probes(domain(n,tile))],n,81000+n,2,5)
        check(r["digest"]==next(t["digest"] for t in data["prior"]["training"] if t["n"]==n),"input")
    fit = fit_profile(train_data["rows"],tile)
    check(isclose(profile["tolerance"],fit["tolerance"],abs_tol=1.e-8),"uncertainty")
    prior = data["prior"]
    for a,b in ((fit["rates"],profile["rates"]),(train(prior["training"],tile),prior["rates"])):
        check(len(a)==len(b)==2 and all(len(u)==len(v) and all(isclose(x,y,abs_tol=1.e-8)
              for x,y in zip(u,v)) for u,v in zip(a,b)),"refit")
    for name,h in data["second"].items():
        if name in data["manifest"] and name!="compiler/folda/row_layout.py":
            check(h==data["manifest"][name],"holdout dependencies")
    for n in TEST:
        d = domain(n,tile)
        menu,short = compile_plans(d,profile)
        saved = data["predicted"][str(n)]
        check(same(menu,saved["menu"]) and saved["short"]==[x["name"] for x in short],"prediction")
        old = legacy(d,prior["rates"])
        trial = data["trials"][str(n)]
        choices = dict(zero=menu[0]["name"],screen=menu[0]["name"])
        r = data[str(n)]
        digest = r["result"]["digest"]
        for label,stage,plans,key in (("screen",82,short,"challenge"),("flat",83,old,"flat"),("full",84,old,"full")):
            if key=="challenge" and len(plans)==1:
                check(trial[key] is None,"unexpected pilot")
                continue
            rec = trial[key]
            timings(rec,[x["name"] for x in plans],n,stage*1000+n,2,7)
            check(rec["digest"]==digest,"trial inputs")
            choices[label] = winner(plans,rec)
        check(choices==trial["choices"],"trial")
        modes,alias = catalog(menu,old)
        y = timings(r["result"],modes,n,85000+n,2,15)
        stages = (0,1,3,7,15)
        a = timings(r["ablation"],[f"oldfree{p}:{j}" for p in (0,1) for j in stages],n,86000+n,2,15)
        check(r["ablation"]["digest"]==digest,"ablation input")
        for p in (0,1):
            tables["stages"].append([device,n,p,*[a[f"oldfree{p}:{j}"] for j in stages]])
        selected = alias[choices["zero"]]
        match = next(k for k,x in modes.items() if x["pipeline"]==menu[0]["pipeline"]
                     and x["bank"]!=menu[0]["bank"] and x["cuts"]==menu[0]["cuts"])
        tables["layer"].append([device,n,len(y),selected,min(y,key=y.get),y[selected],min(y.values()),
            *[gap(y,alias[choices[k]]) for k in ("zero","screen","flat","full")],
            match,y[match],round(y[match]/y[selected],5),train_data["ns"],saved["solve_ns"],
            trial["ref_ns"],*[trial[k]["ns"] if trial[k] else 0 for k in ("challenge","flat","full")]])
    for n in LENGTHS:
        d = domain(n,tile)
        frozen = decisions(d,profile)
        check(same(frozen,data["holdout"][str(n)]),"holdout plan")
        modes,_ = candidates(d,frozen["plans"])
        r = data[str(n)]
        y = timings(r["scan"],modes,n,87000+n,2,5)
        top = sorted(y,key=y.get)[:6]
        keys = set(top)|{x["name"] for x in frozen["plans"]}
        confirm = timings(r["confirm"],keys,n,88000+n,2,19)
        check(r["scan"]["digest"]==r["confirm"]["digest"],"retest")
        u,v = frozen["minimum"],frozen["regular"]
        tables["holdout"].append([device,n,len(y),u,v,min(y,key=y.get),gap(y,u),gap(y,v),
                                  min(confirm,key=confirm.get),gap(confirm,u),gap(confirm,v)])
        if "repeat" in data:
            for k,digest in data["second"].items():
                if k.startswith("inputs/") or k.startswith("sweep/"):
                    check(data["repeat_manifest"][k]==digest,"repeat changed binary, inputs or calibration")
            extra = data["repeat"][str(n)]
            z = timings(extra,modes,n,89000+n,2,11)
            check(extra["digest"]==r["scan"]["digest"] and set(extra["cpu"])==set(modes),"repeat")
            check(all(len(t)==13 and min(t)>0 for t in extra["cpu"].values()),"process timing")
            def occupancy(k):
                return round(median(c/t for c,t in zip(extra["cpu"][k][2:],extra["times"][k][2:])),4)
            tables["repeat"].append([device,n,len(z),u,v,min(z,key=z.get),gap(z,u),gap(z,v),
                                     occupancy(u),occupancy(v),occupancy(min(z,key=z.get))])
    verify_model(device,data,tables)


def breakeven(cost,savings):
    return max(1,ceil(cost/savings)) if savings>0 else ""


def verify_model(device,data,tables):
    app = data["app"]
    config = policy(data["training"]["profile"],data["prior"])
    check(app["policy"]==config and sha256(emit(SOURCE,config).encode()).hexdigest()==
          app["manifest"]["llama-src/src/schedules.inc"],"deployed policy")
    for k in ("gemm.cpp","gemm_sme.cpp"):
        check(app["manifest"]["llama-src/src/folda/"+k]==data["manifest"]["compiler/folda/"+k],"GEMM")
    check(app["manifest"]["llama-src/src/portable.cpp"]==data["manifest"]["benchmarks/pipeline/portable.cpp"],"kernel")
    compact = device=="linux"
    weights = ("01f5502d6ca14ff194699e1a4d939c513178080e5f1f6b5f75081bbf29564383" if compact else
               "16125a6e6330d64fb00a8dd26164f86cbbf69a3ae5d385967c4c2fcbc6a3fa67")
    check(app["manifest"]["model.gguf"]==weights,"different model")
    for label in (["samples"] if compact else ["samples","requests","recheck"]):
        steps = 1 if label=="samples" else 16
        all_rows = app[label]
        lengths = (157,) if compact else TEST if steps==1 else (128,512)
        repeat = 2 if compact or label=="requests" else 4
        check(set(int(r["n"]) for r in all_rows)==set(lengths),"lengths")
        for n in lengths:
            rows = [r for r in all_rows if int(r["n"])==n]
            modes = ["upstream","auto"]+(controls(config,n,compact) if steps==1 else ["sync128"])
            batches = [[r["mode"] for r in rows if int(r["rep"])==i] for i in range(-1,repeat)]
            check(batches[0]==modes and len(rows)==len(modes)*(repeat+1) and
                  all(sorted(b)==sorted(modes) for b in batches) and
                  all(batches[i]==batches[i+1][::-1] for i in range(1,repeat,2)),"model order")
            for r in rows:
                check(int(r["nodes"])==(0 if r["mode"]=="upstream" else 36) and int(r["steps"])==steps
                      and int(r["total_ns"])>=int(r["prefill_ns"])+int(r["decode_ns"])>0
                      and (int(r["decode_ns"])>0)==(steps>1),"actual graph")
            col = "prefill_ns" if steps==1 else "total_ns"
            y = {k:median(int(r[col]) for r in rows if r["mode"]==k and int(r["rep"])>=0) for k in modes}
            up = y.pop("upstream")
            best = min(y,key=y.get)
            first = int(rows[1][col])
            cost = data["training"]["ns"]+data["predicted"][str(n)]["solve_ns"]
            error = max(float(r["error"]) for r in rows)
            valid = all(r["same"]=="1" and 0<=float(r["error"])<1e-4 for r in rows)
            saving = lambda t: breakeven(cost,t-y["auto"]) if valid else ""
            cuts = config["partitions"][str(n)]
            choice = config["choices"][str(n)]
            paired = next((y[k] for k in y if k in cuts and cuts[k]==cuts[choice] and
                           k[-1]==choice[-1] and k.startswith("bank")!=choice.startswith("bank")),"")
            check(steps!=1 or paired,"no same-cuts control")
            decode = median(int(r["decode_ns"]) for r in rows if r["mode"]=="auto" and int(r["rep"])>=0)
            tables["model"].append([device,n,steps,label,len(y),choice,best,
                up,y.get("sync128",""),first,y["auto"],y[best],gap(y,"auto") if valid else "",
                round(up/y["auto"],5) if valid else "",cost,saving(up),saving(y.get("sync128",0)),
                error,valid,sum(int(r["major_faults"]) for r in rows if int(r["rep"])>=0),paired,decode])


HEADERS = {
    "repeat":"device,n,count,minimum,regular,best,minimum_pct,regular_pct,minimum_cpu_wall,regular_cpu_wall,best_cpu_wall",
    "layer":"device,n,count,zero,best,zero_ns,best_ns,zero_pct,screen_pct,flat_pct,full_pct,opposite,opposite_ns,opposite_over_zero,train_ns,solve_ns,ref_ns,challenge_ns,flat_ns,full_ns",
    "stages":"device,n,pipeline,flat_ns,mask_ns,qk_ns,v_ns,y_ns",
    "holdout":"device,n,count,minimum,regular,best,minimum_pct,regular_pct,retest_best,retest_minimum_pct,retest_regular_pct",
    "model":"device,n,steps,phase,count,plan,best,upstream_ns,sync128_ns,first_auto_ns,auto_ns,best_ns,gap_pct,gain,calibrate_solve_ns,payback_upstream,payback_sync128,max_error,valid,major_faults,opposite_layout_ns,auto_decode_ns",
}


def main(root=None):
    archive = DEST/"transfer.json.gz"
    if root:
        data = {k:collect(root/f) for k,f in (("m4","mac"),("linux","linux"))}
    else:
        data = json.loads(gzip.decompress(archive.read_bytes()))
    tables = {key:[] for key in HEADERS}
    for name in ("m4","linux"):
        verify(name,data[name],tables)
    for key,h in data["m4"]["manifest"].items():
        if key!="sweep/native.so":
            check(data["linux"]["manifest"][key]==h,"different source or input")
    for n in TEST+LENGTHS:
        key = "result" if n in TEST else "scan"
        check(data["m4"][str(n)][key]["digest"]==data["linux"][str(n)][key]["digest"],"input mismatch")
    for n in TEST:
        key = f"engine/{n}.ids"
        check(data["m4"]["app"]["manifest"][key]==data["linux"]["app"]["manifest"][key],"prompt")
    for key,rows in tables.items():
        out = io.StringIO()
        out.write(HEADERS[key]+"\n")
        csv.writer(out,lineterminator="\n").writerows(rows)
        path = DEST/f"transfer-{key}.csv"
        if root:
            path.write_bytes(out.getvalue().encode())
        else:
            check(path.read_text()==out.getvalue(),key)
        print("transfer",key,len(rows),"verified")
    if root:
        archive.write_bytes(gzip.compress(json.dumps(data,separators=(",",":"),allow_nan=False).encode(),mtime=0))


if __name__=="__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else None)
