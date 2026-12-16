"""Export or verify paired readouts, full operators, SGEMM and model checks."""
from array import array
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import median,geometric_mean,quantiles
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/"benchmarks/demand_space"),str(ROOT/"compiler/folda")]
from joint_report import archive,replay,CASES,MAIN,SEEDS,table,require
from dense import calibrate

OUT = ROOT/"results/native"
DEVICES = ("m4","linux")
TOL = 1e-4


def checked(e):
    return math.isfinite(e) and 0<=e<TOL


def readouts(source):
    rows,hashes = [],{}
    for device in DEVICES:
        raw = archive(OUT/(device+"-joint.json.gz"),source/device/"joint-run" if source else None)
        data,proof = replay(raw,paired=True)
        for key,r in data.items():
            fingerprint = (r["fixture"],r["masks"])
            require(hashes.setdefault(key,fingerprint)==fingerprint,"unpaired readouts")
        for name,(m,k,q,rank) in CASES.items():
            group = [data[name,s] for s in SEEDS]
            def t(key):
                return median(r["times"][r["plans"][key]] for r in group)
            keys = ("library","native_independent","native","joint","staged")
            plans = {r["plans"]["native"] for r in group}
            require(len(plans)==1,"plan depends on seed")
            def seed_range(key):
                return [r["times"][r["plans"][key]] for r in group]
            rows.append([device,name,m,k,q,rank,plans.pop(),*[f"{t(key)/1000:.3f}" for key in keys],
                         f'{t("native_independent")/t("native"):.5f}',f'{t("library")/t("native"):.5f}',
                         sum(proof[name,s]["pruned"] for s in SEEDS),
                         *[f"{f(seed_range('native'))/1000:.3f}" for f in (min,max)]])
        for count in (7,21):
            selection = rows[-len(CASES):][:count]
            print(device,count,"readout gains vs native independent / library",
                  *[round(geometric_mean(float(r[i]) for r in selection),4) for i in (-5,-4)])
    table(OUT,"readouts.csv","device case m k outputs rank native_plan library_us independent_native_us "
          "native_us unrestricted_us staged_us sharing_gain library_gain pruned_unrestricted native_min_us native_max_us",rows,bool(source))


def model_record(path):
    deps = (path/"linkage").read_text().lower()
    require(all(s not in deps for s in ("accelerate","libblas","openblas")),"linked library")
    result = dict(hashes=(path/"inputs.sha256").read_text().splitlines(),runs=[])
    for n in (128,512):
        stem = f"4-{n}"
        for mode in ("upstream","sync128","joint"):
            folder = path/mode
            graph = list(csv.reader((folder/(stem+".graph")).read_text().splitlines()))
            ops = [a for a in graph if a[1]=="CUSTOM"]
            require(all(a[2:]==["128",str(n),"32","1"] for a in ops),"prefill shape")
            traces = list(csv.DictReader((folder/(stem+".csv")).read_text().splitlines()))
            require(len(traces)==36 and all(checked(float(a["error"])) for a in traces),"model trace")
            errors = []
            for step in (0,8):
                def logits(key):
                    x = array("f",(path/key/f"{stem}-{step}.bin").read_bytes())
                    require(len(x)==151936 and all(map(math.isfinite,x)),"logits")
                    return x
                errors.append(max(abs(a-b) for a,b in zip(logits(mode),logits("upstream"))))
            times = [int(a["ns"]) for a in traces if a["start"]=="0" and a["probe"]=="0"]
            hits = (folder/f"{n}.log").read_text().count(f"FOLDA prefill n={n} ")
            result["runs"].append(dict(n=n,mode=mode,nodes=[v[0] for v in ops],hits=hits,
                                       errors=errors,prefill=times))
    return result


def model(source):
    dest = OUT/"model.json"
    if source:
        dest.write_bytes((json.dumps(model_record(source/"model/eval"),indent=2)+"\n").encode())
    data = json.loads(dest.read_bytes())
    runs = data["runs"]
    require(len(runs)==6 and len(data["hashes"])==3,"model coverage")
    rows = []
    require({(r["n"],r["mode"]) for r in runs}==
            {(n,h) for n in (128,512) for h in ("upstream","sync128","joint")},"model cases")
    for r in runs:
        enabled = r["mode"]!="upstream"
        expect = [f"kqv-{i}" for i in range(36)] if enabled else []
        require(r["nodes"]==expect and r["hits"]==4*int(enabled),"node trace")
        require(len(r["errors"])==2 and all(map(checked,r["errors"])),"logit mismatch")
        require(len(r["prefill"])==2 and min(r["prefill"])>0,"trace timing")
        rows.append([r["n"],r["mode"],len(expect),r["hits"],*r["errors"],r["prefill"][1]])
    table(OUT,"model.csv","tokens path nodes_per_prefill traced_prefills_with_hook "
          "max_error_prefill max_error_step8 single_warm_prefill_ns",rows,bool(source))


def collect(device,source):
    dest = OUT/(device+"-dense.json.gz")
    if source:
        path = source/device/"dense"
        deps = (path/"deps").read_text()
        require(all(k not in deps.lower() for k in ("accelerate","blas","sgemm","dgemm","vdsp")),"deps")
        data = {f.stem:json.loads(f.read_bytes()) for f in sorted(path.glob("*.json"))}
        data["meta"].update(manifest=(path/"manifest").read_text().splitlines(),
                            needed=[v.strip() for v in deps.splitlines() if "NEEDED" in v or "dylib" in v])
        dest.write_bytes(gzip.compress(json.dumps(data,separators=(",",":"),allow_nan=False).encode(),mtime=0))
    return json.loads(gzip.decompress(dest.read_bytes()))


def dense(source,prior=False):
    rows,ops,gains,pairs,readers = [],[],[],{},[]
    prefix = "earlier-" if prior else ""
    for device in DEVICES:
        if prior:
            data = json.loads(gzip.decompress((OUT/(prefix+device+"-dense.json.gz")).read_bytes()))
        else:
            data = collect(device,source)
        meta = data.pop("meta")
        require(len(data)==(7 if prior else 8) and checked(meta["worst"]) and meta["calls"]==96,"kernel checks")
        require(meta["lanes"]>0 and ("0.3.34" if device=="linux" else "Accelerate") in meta["library"],"backend")
        expected = {"mm1024":[1024,1024,1024],"mm2048":[2048,2048,2048],
                    "mm128":[128,4096,2560],"mm512":[512,4096,2560],
                    "op128":[128,4,128,128,0],"op512":[512,4,512,128,0],"op352":[352,1024,64]}
        if not prior:
            expected["readers"] = expected["op352"]
        require({k:r["shape"] for k,r in data.items()}==expected,"shape coverage")
        for name,r in data.items():
            shape = r["shape"]
            fp = (shape,r["digest"])
            require(pairs.setdefault(name,fp)==fp and len(fp[1])==64 and r["seed"]==17629,"inputs")
            times = r["times"]
            mm = name.startswith("mm")
            require(all(len(v)==(12 if mm else 28) and min(v)>0 for v in times.values()),"rounds")
            require(times.keys()==r["pre"].keys()==r["post"].keys(),"checks")
            def worst(key):
                errors = r["pre"][key]+r["post"][key]
                require(len(errors)==(6 if name in ("op128","op512") else 4),"references")
                require(all(math.isfinite(v) and v>=0 for v in errors),"nonfinite")
                return max(errors)
            def t(key):
                return median(times[key][3:])
            if mm:
                m,n,k = shape
                w = meta["lanes"]*2
                def read(d):
                    return {a:r["pilot"][a] for a in d}
                choice,desc,_ = calibrate(math.ceil(m/w),math.ceil(n/w),4,True,read)
                require({k:list(v) for k,v in desc.items()}==r["desc"] and choice==r["choice"],"pilot replay")
                require(times.keys()==set(desc)|{"blas1","blas4","dynamic","stripes_m","stripes_n"},"candidates")
                for key in times:
                    q1,_,q3 = quantiles(times[key][3:],n=4,method="inclusive")
                    rows.append([device,m,n,k,key,int(choice==key),f"{t(key)/1e6:.6f}",
                                 f"{2*m*n*k/t(key):.3f}",f"{worst(key):.9g}",int(checked(worst(key))),
                                 round(r["utilization"].get(key,0),3) or "",f"{q1/1e6:.6f}",f"{q3/1e6:.6f}"])
                def best(keys):
                    return min((a for a in keys if checked(worst(a))),key=t)
                library = best(["blas4","stripes_m","stripes_n"])
                mixed = best([a for a in desc if a.startswith(("mix","queue"))])
                pure = best([a for a in desc if a.startswith(("sme","panel"))])
                dt = t(library)-t(choice)
                cost = r["pack"]+r["prepare"]
                valid = checked(worst(choice))
                gains.append([device,m,n,k,choice,library,mixed,pure,*[f"{t(v)/1e6:.5f}" for v in
                              (choice,library,mixed,pure,"dynamic","blas1")],
                              f"{t(library)/t(choice):.4f}" if valid else "",f"{t(pure)/t(mixed):.4f}",
                              f"{r['pack']/1e6:.3f}",f"{r['prepare']/1e6:.3f}",r["scratch"],
                              math.ceil(cost/dt) if valid and dt>0 else ""])
            elif name=="readers":
                require(fp==(data["op352"]["shape"],data["op352"]["digest"]),"projection inputs")
                for schedule in ("sync128","joint"):
                    keys = [a+"_"+schedule for a in ("native","native_merged","packed","blas","blas_merged")]
                    require(len(times)==10 and all(checked(worst(a)) for a in keys),"projection check")
                    x,merged,packed,lib,combined = map(t,keys)
                    dt = min(lib,combined)-packed
                    readers.append([device,schedule,*[f"{v/1000:.3f}" for v in (x,merged,packed,lib,combined)],
                                    f"{x/packed:.4f}",f"{min(lib,combined)/packed:.4f}",r["pack_ns"],
                                    r["packed_bytes"],math.ceil(r["pack_ns"]/dt) if dt>0 else "",
                                    max(map(worst,keys))])
            else:
                require(len(times)==4,"schedule coverage")
                for schedule in ("sync128","joint"):
                    x,y = ("native_"+schedule,"blas_"+schedule)
                    valid = checked(worst(x)) and checked(worst(y))
                    ops.append([device,name,schedule,f"{t(x)/1e3:.3f}",f"{t(y)/1e3:.3f}",
                                f"{t(y)/t(x):.5f}" if valid else "",worst(x),worst(y),int(valid)])
        print(device,"checked",len(data),"operators and matrix shapes")
    if readers:
        table(OUT,"projection.csv","device schedule native_us merged_us packed_us blas_us blas_merged_us "
              "reuse_gain library_gain pack_ns packed_bytes break_even max_error",readers,bool(source))
    table(OUT,prefix+"gemm.csv","device m n k method selected ms GFLOPs max_error valid cpu_to_wall q1_ms q3_ms",rows,bool(source))
    table(OUT,prefix+"operators.csv","device case schedule native_us library_us gain native_error library_error valid",
          ops,bool(source))
    table(OUT,prefix+"plans.csv","device m n k selected best_library best_mixed best_sme selected_ms library_ms "
          "mixed_ms sme_ms dynamic_one_ms blas_one_ms gain mixed_gain pack_ms search_ms packed_bytes break_even",
          gains,bool(source))


if __name__=="__main__":
    if len(sys.argv)>2:
        raise SystemExit("expected optional raw root")
    src = Path(sys.argv[1]) if len(sys.argv)==2 else None
    if src:
        OUT.mkdir(exist_ok=True)
    readouts(src)
    model(src)
    dense(src)
    if (OUT/"earlier-m4-dense.json.gz").exists():
        dense(src,prior=True)
