"""Reprice every partition, verify the held-out measurements and export gaps."""
import csv
import gzip
from hashlib import sha256
import io
import json
from math import isclose
from pathlib import Path
from statistics import median
import sys

from range_policy import (ROOT,TRAIN,TEST,domain,probes,train,finalists,pick,catalog,generate)
from range_export import policy,emit
from range_context import choose

DEST = ROOT/"results/native"
SOURCE = ROOT/"benchmarks/native/schedules.json"
LEGACY = {t["shape"][0]:t for t in json.loads(SOURCE.read_bytes())["tests"] if len(t["shape"])==5}
PLATFORMS = ("m4","linux")


def check(condition,label):
    if not condition:
        raise ValueError(label)


def manifest(folder):
    return {k:v for v,k in (line.split() for line in (folder/"manifest").read_text().splitlines())}


def fetch(folder,device):
    if not folder:
        return json.loads(gzip.decompress((DEST/f"range-{device}.json.gz").read_bytes()))
    folder = folder/("range_"+device)
    root = folder/"sweep"
    data = {k:json.loads((root/(k+".json")).read_bytes()) for k in ["frozen","prices",*map(str,TEST)]}
    deps = (root/"deps").read_text().lower()
    check(not any(word in deps for word in ("blas","accelerate","vdsp","sgemm","dgemm")),"linkage")
    data["deps_sha256"] = sha256(deps.encode()).hexdigest()
    data["manifest"] = manifest(root)
    data["environment"] = [l for l in (root/"job.log").read_text().splitlines() if l.startswith(
        ("tile ","Python ","Apple clang version","clang version ","ProductVersion:","hw.memsize:",
         "Vendor ID:","L2 cache:","CPU(s):","machdep.cpu.brand_string:","pid ")) and len(l)<180]
    for key,rel in (("app","range_eval"),("context","context/range_eval"),("pilot","context/survey")):
        f = folder/rel
        if f.is_dir():
            record = dict(samples=list(csv.DictReader((f/"samples.csv").read_text().splitlines())),
                          policy=json.loads((f/"policy.json").read_bytes()),manifest=manifest(f))
            for name in (("trace",) if key=="pilot" else ("markers","before","after")):
                record[name] = (f/name).read_text().splitlines()
            data[key] = record
    return data


def timings(record,keys,n,seed,skip,reps):
    check(record["n"]==n and record["seed"]==seed and set(record["times"])==set(keys)
          and set(record["errors"])==set(keys),"coverage")
    out = {}
    for key,seq in record["times"].items():
        check(len(seq)==skip+reps and min(seq)>0,"timing count or sign")
        errors = record["errors"][key]
        check(len(errors)==6 and all(0<=e<1.e-4 for e in errors),"numerical check")
        out[key] = median(seq[skip:])
    return out


def verify(device,data,summary):
    tile = data["prices"]["tile"]
    rates = data["prices"]["rates"]
    rows = data["prices"]["training"]
    check(tuple(row["n"] for row in rows)==TRAIN and not set(TRAIN)&set(TEST),"held-out split")
    for n,r in zip(TRAIN,rows):
        timings(r,[f"{p}-{h}" for p in (0,1) for h in probes(domain(n,tile))],n,71000+n,2,5)
    fitted = train(rows,tile)
    for p in (0,1):
        check(all(isclose(x,y,rel_tol=1.e-7,abs_tol=1.e-8) for x,y in zip(fitted[p],rates[p])),"refit")
    selected = []
    for n in TEST:
        d = domain(n,tile)
        saved = data["frozen"][str(n)]
        plans = finalists(d,rates)
        check(json.loads(json.dumps(plans))==saved["menu"] and len(plans)<=4,"compiled menu")
        trial = saved["trial"]
        timings(trial,[p["name"] for p in plans],n,72000+n,2,7)
        choice = pick(plans,trial)["name"]
        check(saved["choice"]==choice,"changed choice")
        predicted = min(plans,key=lambda p:(p["ticks"],p["name"]))["name"]
        entries = catalog(d,plans,LEGACY.get(n))
        all_plans,alias = generate(d,entries,LEGACY.get(n))
        raw = data[str(n)]
        check(raw["sweep"]["digest"]==raw["confirm"]["digest"]==trial["digest"],"mismatched input")
        sweep = timings(raw["sweep"],all_plans,n,73000+n,1,5)
        leaders = sorted(sweep,key=sweep.get)[:6]
        keys = set(leaders)|{alias[k] for k in entries if not k.startswith("h")}
        confirm = timings(raw["confirm"],keys,n,74000+n,3,19)
        best,again = min(sweep,key=sweep.get),min(confirm,key=confirm.get)
        winner = alias[choice]
        gap = lambda times,name: (times[name]/min(times.values())-1)*100
        regular_key = min((k for k in sweep if k.startswith("h")),key=sweep.get)
        reference = "h0-128"  # Evaluation only, with the new key width and buffer reuse.
        cuts = entries[choice][1]
        free = next(p for p in plans if p["name"]=="free0")
        summary.append([device,n,tile,len(list(d.feasible_heights())),len(sweep),len(plans),
                        free["edges"],free["inserts"],choice,winner,best,again,
                        sweep[winner],sweep[best],round(gap(sweep,winner),5),confirm[winner],confirm[again],
                        round(gap(confirm,winner),5),round(gap(sweep,alias[predicted]),5),
                        regular_key,sweep[regular_key],round(gap(sweep,reference),5) if reference in sweep else None,
                        saved["solve_ns"],saved["pilot_ns"],raw["validation_ns"],
                        "|".join(str(j-i) for i,j in zip((0,)+cuts,cuts))])
        selected.append((gap(sweep,winner),gap(confirm,winner)))
    for label,values in zip(("all","confirm"),zip(*selected)):
        print(device,label,"median/max gap %",round(median(values),4),round(max(values),4),
              "hits",sum(v==0 for v in values),"within 2%",sum(v<=2 for v in values))
    return [r["digest"] for r in rows]+[data[str(n)]["sweep"]["digest"] for n in TEST]


def deployment_manifest(app,config):
    check(config==app["policy"],"different exported program")
    m = app["manifest"]
    check(sha256(emit(SOURCE,config).encode()).hexdigest()==m["llama-src/src/schedules.inc"],"graph schedule")
    origin = json.loads(gzip.decompress((DEST/"phase-m4.json.gz").read_bytes()))["manifest"]
    for k in ("128.ids","512.ids","qwen3-4b-f32.gguf"):
        check(m[k]==origin[k],"changed model input")


def app_report(device,data,summary,stage):
    app = data[stage]
    original = config = policy(SOURCE,data["prices"],data["frozen"])
    if stage=="context":
        pilot = data["pilot"]
        deployment_manifest(pilot,config)
        check(pilot["manifest"]["benchmarks/native/phase.cpp"]==app["manifest"]["benchmarks/native/phase.cpp"],
              "pilot version")
        config,records = choose(config,pilot["samples"],pilot["trace"])
        for n,values in records.items():
            print("node pilot median ns",n,{k:median(v) for k,v in values.items()})
    deployment_manifest(app,config)
    markers = []
    for r in app["samples"]:
        n,mode = r["n"],r["schedule"]
        check(r["backend"]==("library" if mode=="upstream" else "native"),"backend")
        markers.append(f'AUDIT {n} {r["rep"]} {r["backend"]} {mode}')
        if mode!="upstream":
            tag = config["choices"][n] if mode=="auto" else mode
            p = int(tag.endswith("1") or tag in ("joint","wave"))
            markers.append(f'FOLDA prefill n={n} lanes={2 if p else 4} asynchronous={p}')
        check(int(r["ns"])>0 and 0<=float(r["max_error"])<1.e-4 and r["top1"]=="1","prefill validation")
    check(app["markers"]==markers,"prefill path")
    for n,choice in config["choices"].items():
        modes = {"sync128","joint","wave",*config["partitions"][n]}
        rows = [r for r in app["samples"] if r["n"]==n]
        blocks = [[r["schedule"] for r in rows if int(r["rep"])==i] for i in range(-1,4)]
        check(all(len(s)==len(modes)+2 and set(s)==modes|{"upstream","auto"} for s in blocks)
              and blocks[1]==blocks[2][::-1] and blocks[3]==blocks[4][::-1],"model order")
        def time(key):
            return median(int(r["ns"]) for r in rows if r["schedule"]==key and int(r["rep"])>=0)
        fastest = min(modes,key=lambda k:(time(k),k))
        base = original["choices"][n]
        pilot_ns = next((int(r["ns"]) for r in data["pilot"]["samples"] if r["n"]==n
                         and r["schedule"]=="survey"),None) if stage=="context" else None
        summary.append([device,stage,n,choice,fastest,len(modes),time("upstream"),time("sync128"),
                        time("joint"),time("wave"),time(choice),time("auto"),time(fastest),
                        round(100*(time(choice)/time(fastest)-1),5),round(time("upstream")/time("auto"),5),
                        base,time(base),round(100*(time(base)/time(fastest)-1),5),pilot_ns,
                        round(100*(time("auto")/time(fastest)-1),5),
                        max(float(r["max_error"]) for r in rows),
                        sum(int(r["major_faults"]) for r in rows if int(r["rep"])>=0)])


def main(source):
    summary,app,archives,hashes = [],[],{},[]
    for device in PLATFORMS:
        data = fetch(source,device)
        archives[device] = data
        hashes.append((verify(device,data,summary),
                       {k:v for k,v in data["manifest"].items() if k!="sweep/native.so"}))
        if "app" in data:
            for key in ("app","context"):
                app_report(device,data,app,key)
    check(hashes[0]==hashes[1],"device input or source mismatch")
    check(len(app)>=4,"missing model")
    for name,head,values in (
        ("range","device n tile heights tested pilots edges inserts selected implementation fastest retest_fastest "
         "selected_ns best_ns gap_pct retest_ns retest_best_ns retest_gap_pct model_only_gap_pct "
         "best_uniform best_uniform_ns sync128_new_width_gap_pct solve_ns pilot_ns sweep_and_retest_ns heights_in_order",summary),
        ("range-prefill","device stage n choice fastest options upstream_ns sync128_ns joint_ns wave_ns "
         "choice_ns auto_ns fastest_ns gap_pct vs_upstream isolated isolated_ns isolated_gap_pct "
         "pilot_ns auto_vs_best_pct max_error timed_major_faults",app)):
        buf = io.StringIO()
        w = csv.writer(buf,lineterminator="\n")
        w.writerow(head.split())
        w.writerows(values)
        p = DEST/(name+".csv")
        if source:
            p.write_bytes(buf.getvalue().encode())
        else:
            check(p.read_text()==buf.getvalue(),name)
    if source:
        for device,entries in archives.items():
            blob = json.dumps(entries,allow_nan=False,separators=(",",":")).encode()
            (DEST/f"range-{device}.json.gz").write_bytes(gzip.compress(blob,mtime=0))


if __name__=="__main__":
    if len(sys.argv)>2:
        raise SystemExit("optional RAW parent directory")
    main(Path(sys.argv[1]) if len(sys.argv)==2 else None)
