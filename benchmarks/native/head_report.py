"""Replay the complete head and cache studies with the standard library."""
import csv
import gzip
import io
import json
import sys
from pathlib import Path
from statistics import median,geometric_mean
from math import isfinite

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"compiler/folda"))
from head_cost import schedules,policies,tile_frontier

OUT = ROOT/"results/native"
SEEDS = (19417,19447,19469,19489,19501)
CASES = {
    "within":(256,1024,4,8,3),"boundary":(256,1024,4,9,3),
    "small":(128,1024,6,6,3),"short":(256,128,6,16,3),
    "medium":(256,1024,6,16,3),"long":(256,4096,6,16,3),
    "aligned":(256,1024,6,32,3),"tail":(193,1025,6,11,3),
    "eight":(512,1024,8,12,4),"full":(352,1024,3,64,3),
    "near":(256,1024,4,9,4),
}
CONTROLS = ("independent","rank","endpoints","staged","joint")


def require(test,why):
    if not test:
        raise ValueError(why)


def read(path):
    return list(map(json.loads,path.read_text().splitlines()))


def archive(source,device):
    target = OUT/f"heads-{device}.json.gz"
    if source:
        result = {}
        for index in ("first","repeat"):
            folder = source/(("u_" if index=="first" else "h_")+("mac" if device=="m4" and index=="first" else device))/"heads"
            deps = (folder/"deps").read_text().lower()
            require(not any(k in deps for k in ("blas","accelerate","sgemm","dgemm","vdsp")),"native deps")
            result[index] = dict(meta=json.loads((folder/"meta.json").read_bytes()),
                                 manifest=(folder/"manifest").read_text().splitlines(),
                                 runs=read(folder/"runs.jsonl"))
            if index=="repeat":
                result["reuse"] = read(folder/"reuse.jsonl")
        folder = source/("edge_"+device)/"heads"
        deps = (folder/"deps").read_text().lower()
        require(not any(k in deps for k in ("blas","accelerate","sgemm","dgemm","vdsp")),"deps")
        result["edge"] = dict(manifest=(folder/"manifest").read_text().splitlines(),
                              runs=read(folder/"frontier.jsonl"))
        folder = source/("pre_"+device)/"heads"
        deps = (folder/"deps").read_text().lower()
        require(not any(k in deps for k in ("blas","accelerate","sgemm","dgemm","vdsp")),"deps")
        result["preloaded"] = dict(manifest=(folder/"manifest").read_text().splitlines(),
                                   load_ns=int((folder/"load_ns").read_text()),
                                   runs=read(folder/"frontier.jsonl"))
        return result
    return json.loads(gzip.decompress(target.read_bytes()))


def index(items,hashes):
    data = {(r["name"],r["seed"]):r for r in items}
    require(len(items)==len(data) and data.keys()=={(n,s) for n in CASES for s in SEEDS},"coverage")
    for k,r in data.items():
        require(len(r["digest"])==64 and hashes.setdefault(k,r["digest"])==r["digest"],"unpaired")
    return data


def valid(errors):
    return len(errors)==2 and all(0<=v<1e-4 for v in errors)


def times(t,n):
    return len(t)==n and all(type(v) is int and v>0 for v in t)


def check_run(r):
    m,k,q,d,rank = CASES[r["name"]]
    tile = r["tile"]
    require(r["shape"]==[m,k,q,d] and rank==r["rank"] and r["workers"]==4 and tile==32,"signature")
    desc = {}
    require(set(r["layouts"])=={str(w) for w in range(rank,q+1)},"widths")
    for w in range(rank,q+1):
        layout = r["layouts"][str(w)]
        aligned = (d*w+tile-1)//tile*tile
        require(layout["columns"]==aligned and layout["pack_ns"]>0 and
                len(set(layout["selected"]))==w and set(range(rank))<=set(layout["selected"])<=set(range(q))
                and len(layout["terms"])==q,"layout")
        desc.update({f"{w}.{name}":list(args) for name,args in schedules(m,w*d,tile,True,4).items()})
    require(r["schedules"]==desc and all(r[key].keys()==desc.keys()
            for key in ("pilot","gate","pre","post","times")),"schedule coverage")
    require(all(times(t,8) for t in r["pilot"].values()) and
            all(times(t,30) for t in r["times"].values()),"rounds")
    permitted = {key for key,e in r["gate"].items() if valid(e)}
    require(policies(r["pilot"],desc,q)==r["choices"] and
            policies(r["pilot"],permitted,q)==r["accepted"],"decision replay")
    require(set(r["accepted"])==set(CONTROLS),"controls")
    require(all(valid(r[phase][key]) for key in desc for phase in ("gate","pre","post")),
            "ordinary fixture failed accuracy")
    if r["seed"]==SEEDS[0]:
        require(r["compiled"][0] in desc and valid(r["compiled"][1:]),"compiled API")
    return {a:median(t[5:]) for a,t in r["times"].items()}


def summarize(device,trial,block,hashes,rows,tiles):
    stress = block["meta"]["stress"]
    require(stress["selected"].startswith("3.") and any(k.startswith("2.") for k in stress["errors"]),
            "cancellation selection")
    for key,e in stress["errors"].items():
        require(valid(e) if key.startswith("3.") else e==[2**-12]*2,"cancellation retained")
    data = index(block["runs"],hashes)
    elapsed = {key:check_run(r) for key,r in data.items()}
    ratios = []
    partial = correct = different = 0
    for name,(m,k,q,d,rank) in CASES.items():
        keys = [(name,s) for s in SEEDS]
        def pick(x,a):
            return data[x]["accepted"][a]
        def values(a):
            return [elapsed[x][pick(x,a)] for x in keys]
        def cost(a):
            return median(values(a))
        def fixed(a):
            return median(elapsed[x][a] for x in keys)
        widths = [int(pick(x,"joint").split(".")[0]) for x in keys]
        partial += sum(rank<w<q for w in widths)
        different += sum(pick(x,"joint")!=pick(x,"staged") for x in keys)
        correct += sum(elapsed[x][pick(x,"joint")]==min(elapsed[x].values()) for x in keys)
        ratios.append([cost(a)/cost("joint") for a in CONTROLS[:-1]])
        rows.append([device,trial,name,m,k,q,d,rank,*[f"{cost(a)/1000:.3f}" for a in CONTROLS],
                     *[f"{x:.5f}" for x in ratios[-1]],f'{min(values("joint"))/1e3:.3f}',
                     f'{max(values("joint"))/1e3:.3f}',*[pick(x,"joint") for x in keys]])
        for w in range(rank,q+1):
            info = data[keys[0]]["layouts"][str(w)]
            tiles.append([device,trial,name,w,info["columns"],info["bytes"],sum(info["terms"]),
                          *[f"{fixed(str(w)+'.'+mode)/1e3:.3f}" for mode in ("sme1","panel4")]])
    err = max(max(v) for r in data.values() for p in ("gate","pre","post") for v in r[p].values())
    print(device,trial,"independent, rank, endpoints, staged",
          *[round(geometric_mean(a),5) for a in zip(*ratios)],
          "intermediate",partial,"different",different,"best",correct,"max_error",f"{err:.3g}")


def cache(device,items,hashes,table):
    data = index(items,hashes)
    ratios = []
    for name in CASES:
        first = data[name,SEEDS[0]]["reuse"]
        for seed in SEEDS:
            r = data[name,seed]
            for mode in ("fresh","reuse"):
                p = r[mode]
                hit = mode=="reuse" and seed!=SEEDS[0]
                require(p["hit"]==hit and times(p["times"],30) and
                        all(valid(p[phase]) for phase in ("errors","pre","post")),"cache check")
                require(isfinite(p["total"]) and p["total"]>0 and p["tune"]>=0 and
                        (p["tune"]==0)==hit and p["total"]>=sum(p[a] for a in
                        ("analysis","factor","pack","tune","gate")),"accounting")
                if hit:
                    require(p["layouts"]==1 and p["key"]==first["key"],"unreplayed cache hit")
            if seed==SEEDS[0]:
                continue
            a,b = r["fresh"],r["reuse"]
            ta,tb = [median(p["times"][5:]) for p in (a,b)]
            ratios.append((a["total"]/b["total"],ta/tb))
            table.append([device,name,seed,a["key"],b["key"],a["total"],b["total"],
                          *[b[key] for key in ("analysis","factor","pack","gate")],
                          int(ta),int(tb),*[f"{g:.5f}" for g in ratios[-1]]])
    print(device,"paired fresh / reuse",
          *[round(geometric_mean(a),5) for a in zip(*ratios)],
          "compile_ms",*[round(median(r[k]["total"] for (_,s),r in data.items()
                                     if s!=SEEDS[0])/1e6,3) for k in ("fresh","reuse")])


HOLDOUT = {
    "five7": (96,768,5,7,3), "five12": (160,1536,5,12,3), "five19": (288,768,5,19,3),
    "seven9": (224,2048,7,9,4), "seven13": (320,1536,7,13,4), "seven23": (160,3072,7,23,4),
}


def frontier(device,trial,raw,hashes,rows):
    data = {(r["name"],r["seed"]):r for r in raw["runs"]}
    expect = {(n,s) for n in HOLDOUT for s in SEEDS}
    require(data.keys()==expect and len(data)==len(raw["runs"]),"holdout")
    totals = [0,0]
    gains = []
    for name,(m,k,q,d,r) in HOLDOUT.items():
        for seed in SEEDS:
            item = data[name,seed]
            require(hashes.setdefault((name,seed),item["digest"])==item["digest"],"holdout bytes")
            pair = []
            for i,policy in enumerate(("all","frontier")):
                p = item[policy]
                require(p["shape"]==[m,k,q,d] and p["rank"]==r and p["tile"]==32,"holdout shape")
                widths = tuple(range(r,q+1))
                if i:
                    widths = tile_frontier(widths,d,p["tile"])
                expected = {f"{w}.{a}":list(v) for w in widths
                            for a,v in schedules(m,w*d,p["tile"],True,4).items()}
                require(p["schedules"]==expected and p["pilot"].keys()==expected.keys()
                        and all(times(t,8) for t in p["pilot"].values()),"frontier candidate set")
                require(p["selected"]==policies(p["pilot"],expected,q)["joint"] and
                        not p["rejected"] and p["status"]=="validated" and
                        all(valid(e) for e in (p["pre"],p["post"],[p["fp32"],p["fp64"]])),"frontier gate")
                require(times(p["times"],30) and p["total_ns"]>=p["compile_ns"]>=
                        p["tune_ns"]+p["validation_ns"]>0,"frontier costs")
                totals[i] += len(expected)
                pair.append((len(expected),p["selected"],p["total_ns"],median(p["times"][5:])))
            a,b = pair
            gains.append((a[2]/b[2],a[3]/b[3]))
            rows.append([device,trial,name,seed,*a,*b,*[f"{x:.6f}" for x in gains[-1]]])
    print(device,trial,"holdout candidates",*totals,"compile / forward gain",
          *[round(geometric_mean(a),5) for a in zip(*gains)])


def main(source=None):
    hashes,rows,tiles,reuse,edge = {},[],[],[],[]
    datasets = {}
    for device in ("m4","linux"):
        dataset = datasets[device] = archive(source,device)
        for trial in ("first","repeat"):
            summarize(device,trial,dataset[trial],hashes,rows,tiles)
        cache(device,dataset["reuse"],hashes,reuse)
        require(dataset["preloaded"]["load_ns"]>0,"loader cost")
        for trial in ("edge","preloaded"):
            frontier(device,trial,dataset[trial],hashes,edge)
    if source:
        for device,raw in datasets.items():
            blob = json.dumps(raw,allow_nan=False,separators=(",",":")).encode()
            (OUT/f"heads-{device}.json.gz").write_bytes(gzip.compress(blob,mtime=0))
    for path,columns,values in (
        ("head-frontier","device trial case seed candidates_all plan_all compile_all_ns forward_all_ns "
         "candidates_kept plan_kept compile_kept_ns forward_kept_ns compile_gain forward_gain",edge),
        ("heads","device trial case m k q d rank independent_us rank_us endpoints_us staged_us joint_us "
         "vs_independent vs_rank vs_endpoints vs_staged min_us max_us "+" ".join(f"s{i}" for i in SEEDS),rows),
        ("head-widths","device trial case width padded_cols plan_bytes terms sme1_us panel4_us",tiles),
        ("head-reuse","device case seed fresh cached fresh_ns cached_ns analysis_ns factor_ns pack_ns "
         "validation_ns fresh_forward_ns cached_forward_ns compile_gain forward_gain",reuse)):
        text = io.StringIO()
        writer = csv.writer(text,lineterminator="\n")
        writer.writerow(columns.split())
        writer.writerows(values)
        target = OUT/(path+".csv")
        if source:
            target.write_bytes(text.getvalue().encode())
        else:
            require(target.read_text()==text.getvalue(),path)


if __name__=="__main__":
    if len(sys.argv)>2:
        raise SystemExit("expected optional raw root")
    main(Path(sys.argv[1]) if len(sys.argv)==2 else None)
