"""Extract numeric evidence from archived runs and regenerate the public medians."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"deployment"))
import summarize as reference

MODES = ("upstream","joint","wave","sync128")


def save(path, rows):
    with path.open("w", newline="", encoding="utf8") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def samples(root, dest):
    timings, plans, counts = [], [], []
    for machine in ("m4","linux"):
        for cap in (128,96):
            folder = root/(machine if cap==128 else machine+"96")
            if cap==96 and machine=="m4" and (root/"clean96").exists():
                folder = root/"clean96"
            for line in (folder/"all.sha256").read_text().splitlines():
                sha,path = line.split()
                assert hashlib.sha256((folder/path).read_bytes()).hexdigest()==sha
            runs = sorted((folder/"raw").glob("*.json"))
            assert len(runs)==5
            for path in runs:
                run = json.loads(path.read_text())
                assert run["warm"]==3 and len(run["tests"])==3
                for t in run["tests"]:
                    case = "proj352" if len(t["shape"])==3 else "qwen"+str(t["shape"][0])
                    base = dict(machine=machine,cap=cap,case=case,seed=run["seed"])
                    assert len(t["rounds"])==18
                    for name,p in t["plans"].items():
                        errors = t["errors"][name]
                        assert max(errors)<1e-4 and (p["extent"]<=t["budget"] or name=="merged")
                        values = [r[name][0] for r in t["rounds"]]
                        timings.append(dict(**base,method=name,us=median(values[3:])/1000,
                            max_error=max(errors),budget=t["budget"],bytes=p["extent"],
                            taken=median(r[name][1] for r in t["rounds"][3:]),
                            rounds_ns="|".join(map(str,values))))
                    joint = t["plans"]["joint"]
                    plans.append(dict(**base,calibration_us=t["calibration_ns"]/1000,
                        solve_us=t["search_ns"]["joint"]/1000,predicted_us=joint["time"]/1000,
                        tiles=len(joint["tiles"]),overlaps=sum(joint["flags"]),
                        rows="|".join(str(z[1]) for z in joint["tiles"]),
                        early="".join(str(int(v)) for v in joint["flags"]),
                        offsets="|".join(map(str,joint["offsets"]))))
                    for event,entry in t.get("counters",{}).items():
                        for method,x in entry["values"].items():
                            good = x is not None and x[1]==x[2] and x[1]>0
                            counts.append(dict(**base,method=method,event=event,kind=entry["kind"],
                                code=entry["code"],count=x[0] if x else "",enabled=x[1] if x else "",
                                running=x[2] if x else "",per_forward=x[0]/5 if good else ""))
    save(dest/"timings.csv",timings)
    save(dest/"plans.csv",plans)
    save(dest/"counters.csv",counts)


def checks(root,dest):
    source = root.parent/"deployment"/"formal"
    out = []
    for n in (128,512):
        refs = [reference.vector(source/"references"/f"{n}-{suffix}.bin",fmt,2*reference.VOCAB)
                for suffix,fmt in [("upstream","f"),("64","d")]]
        for i,step in enumerate((0,8)):
            name = f"4-{n}-{step}.bin"
            upstream = reference.vector(source/"profile"/name,"f",reference.VOCAB)
            for mode in MODES[1:]:
                folder = root/"checks"/mode
                graph = (folder/f"4-{n}.graph").read_text()
                assert graph.count(",CUSTOM,")==36
                y = reference.vector(folder/name,"f",reference.VOCAB)
                a,b = (reference.compare(y,v[i*reference.VOCAB:(i+1)*reference.VOCAB]) for v in refs)
                c = reference.compare(y,upstream)
                out.append(dict(method=mode,length=n,step=step,fp32=a,fp64=b,original=c,
                                strict=max(a,b,c)<1e-4,bytes_sha256=hashlib.sha256((folder/name).read_bytes()).hexdigest()))
    save(dest/"checks.csv",out)


def requests(root,dest):
    out = []
    original = {}
    for rep in (0,1):
        for mode in MODES:
            # An overlapping background run invalidated the second sweep.
            # Use the entire isolated repeat when present, never individual points.
            batch = "http_clean" if rep==1 and (root/"http_clean").exists() else "http"
            server = root/batch/f"{rep}-{mode}"/"server"
            log = (server/"log").read_text()
            proc = json.loads((server/"process.json").read_text())
            assert proc["exit_code"]==0
            rows = reference.rows(server/"requests.jsonl")
            assert len(rows)==6
            for r in rows:
                n,req = r["n"],r["request"]
                if mode!="upstream":
                    assert log.count(f"FOLDA prefill n={n} ")>=3
                assert n==r["evaluated"]==r["timings"]["prompt_n"] and not r["timings"]["cache_n"]
                assert r["predicted"]==r["generated"]==16 and not r["truncated"]
                ids = [x for _,tokens in r["events"] for x in tokens]
                if mode=="upstream":
                    original[rep,n,req] = ids
                out.append(dict(method=mode,batch=batch,rep=rep,length=n,request=req,
                    same_tokens=original[rep,n,req]==ids,first_ns=r["ttft_ns"],end_ns=r["end_ns"],
                    prompt_ms=r["timings"]["prompt_ms"],peak_bytes=proc["peak_rss_bytes"],
                    ready_ns=proc["ready_ns"]))
    save(dest/"requests.csv",out)


def read(path):
    with path.open(newline="",encoding="utf8") as f:
        return list(csv.DictReader(f))


def summaries(folder):
    groups = defaultdict(dict)
    extents = {}
    for r in read(folder/"timings.csv"):
        key = (r["machine"],r["cap"],r["case"],r["method"])
        ns = list(map(int,r["rounds_ns"].split("|")))
        assert len(ns)==18 and min(ns)>0 and float(r["max_error"])<1.e-4
        assert median(ns[3:])/1e3==float(r["us"])
        assert r["seed"] not in groups[key]
        groups[key][r["seed"]] = float(r["us"])
        if r["method"]=="joint":
            extents[(*key[:3],r["seed"])] = int(r["bytes"])
    operators = []
    for (platform,cap,case,method),v in groups.items():
        base = groups[platform,cap,case,"joint"]
        assert len(v)==5 and v.keys()==base.keys()
        operators.append(dict(machine=platform,cap=cap,case=case,method=method,us=median(v.values()),
            vs_joint=median(v.values())/median(base.values()),joint_wins=sum(base[s]<x for s,x in v.items()),
            min_us=min(v.values()),max_us=max(v.values())))
    checks = read(folder/"checks.csv")
    assert len(checks)==12 and all(max(float(r[k]) for k in ("fp32","fp64","original"))<1.e-4 for r in checks)
    assert {(r["method"],int(r["length"]),int(r["step"])) for r in checks} == {
        (mode,n,step) for mode in MODES[1:] for n in (128,512) for step in (0,8)}
    plans = read(folder/"plans.csv")
    assert len(plans)==60
    for plan in plans:
        rows = list(map(int,plan["rows"].split("|")))
        offsets = list(map(int,plan["offsets"].split("|")))
        flags = plan["early"]
        n = {"qwen128":128,"qwen512":512,"proj352":352}[plan["case"]]
        assert len(rows)==len(offsets)==len(flags)==int(plan["tiles"]) and flags[0]=="0"
        assert sum(rows)==(n if n==352 else 4*n)
        assert flags.count("1")==int(plan["overlaps"])
        end = peak = last = 0
        for i,(count,offset) in enumerate(zip(rows,offsets)):
            end += count
            size = 4*count*(1024 if n==352 else (end+255)//256*64)
            assert 0 <= offset and offset+size <= int(plan["cap"])*4*(1024 if n==352 else n)
            if flags[i]=="1":
                assert offset+size<=offsets[i-1] or offsets[i-1]+last<=offset
            peak = max(peak,size+(last if flags[i]=="1" else 0))
            last = size
        assert peak == extents.pop((plan["machine"],plan["cap"],plan["case"],plan["seed"]))
    assert not extents
    groups = defaultdict(dict)
    for r in read(folder/"requests.csv"):
        if int(r["request"]):
            key = r["length"],r["method"]
            assert r["request"] not in groups[key]
            groups[key][r["request"]] = r
    model = []
    for (n,mode),v in groups.items():
        base = groups[n,"upstream"]
        assert sorted(v)==["1","2","3","4"]
        def med(k):
            return median(float(r[k]) for r in v.values())
        model.append(dict(length=n,method=mode,first_ms=med("first_ns")/1e6,
            end_ms=med("end_ns")/1e6,prompt_tps=1000*int(n)/med("prompt_ms"),
            subsequent_tps=15e9/median(int(r["end_ns"])-int(r["first_ns"]) for r in v.values()),
            first_wins=sum(int(r["first_ns"])<int(base[i]["first_ns"]) for i,r in v.items()),
            end_wins=sum(int(r["end_ns"])<int(base[i]["end_ns"]) for i,r in v.items()),
            same_tokens=sum(r["same_tokens"]=="True" for r in v.values()),
            peak_bytes=max(int(r["peak_bytes"]) for r in v.values())))
    assert len(model)==8 and len(operators)==136
    return {"operators.csv":operators,"model.csv":model}


def main(folder,archive=None):
    if not __debug__:
        raise RuntimeError("checks must be enabled")
    if archive:
        folder.mkdir(parents=True,exist_ok=False)
        samples(archive,folder)
        checks(archive,folder)
        requests(archive,folder)
    for filename,rows in summaries(folder).items():
        if archive:
            save(folder/filename,rows)
        else:
            assert read(folder/filename)==[{k:str(v) for k,v in r.items()} for r in rows]
        print(filename,len(rows),"verified")
    frozen = folder/"frozen.json"
    if archive:
        source = json.loads((archive/"m4/raw/16001.json").read_text())
        tests = [dict(shape=t["shape"],plans={k:t["plans"][k] for k in MODES[1:]})
                 for t in source["tests"] if len(t["shape"])==5]
        frozen.write_text(json.dumps(dict(seed=source["seed"],tests=tests))+"\n")
    if frozen.is_file():
        from inject import emit
        header = emit(frozen)
        if archive and (archive/"proof/llama-src/src/schedules.inc").is_file():
            assert header==(archive/"proof/llama-src/src/schedules.inc").read_text()
        print("Schedule header SHA256",hashlib.sha256(header.encode()).hexdigest())


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
