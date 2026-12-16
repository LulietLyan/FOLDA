"""Reprice the archived Arm plans. Only standard Python is needed."""
import gzip
import json
from hashlib import sha256
from pathlib import Path
from statistics import geometric_mean, median
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/"benchmarks/paper"),str(ROOT/"compiler/folda")]
from protocol import MAIN, SEEDS, WARM, ROUNDS, TOL
from report import table, require, verify_run
from transfer_cases import TARGETS,PROBE,SHAPES
from physical_cost import Surface,split_bound,interaction

DEST = ROOT/"results/demand_space/joint"
SWEEP = {f"r{q-1}k{k}":(384,k,q,q-1) for q in (4,6) for k in (64,128,256,512,1024,2048)}
LARGE = {"pairs8":(256,2048,8,4),"full8":(256,2048,8,8)}
CASES = {**{n:spec[1:] for n,spec in MAIN.items()},**SWEEP,**LARGE}
KEYS = ("library","independent","staged","rank","whole","no_za","additive","coupled","joint","best_tested")


def archive(dest,folder):
    if folder:
        profile = json.loads((folder/"profile.json").read_bytes())
        runs = [json.loads(f.read_bytes()) for f in sorted((folder/"runs").glob("*.json"))]
        proof = list(map(json.loads,(folder/"proof.jsonl").read_text().splitlines()))
        data = dict(profile=profile,runs=runs,proof=proof)
        text = json.dumps(data,allow_nan=False,separators=(",",":")).encode()
        dest.write_bytes(gzip.compress(text,mtime=0))
    return json.loads(gzip.decompress(dest.read_bytes()))


def replay(data,*,paired=False):
    profile = data["profile"]
    digest = sha256(json.dumps(profile,separators=(",",":")).encode()).hexdigest()
    surface = Surface(profile)
    require(len(profile["points"])==168 and profile["warm"]==4 and profile["trials"]==13,"profile")
    for p in profile["points"]:
        m,k,q = p["m"],p["k"],p["q"]
        expect = {f"{w}.{h.name}" for w in range(1,q+1) for h in surface.kernels if h.accepts(m,k,q,w)}
        require(p["ns"].keys()==expect and 0<=p["error"]<TOL and
                all(len(v)==17 and min(v)>0 for v in p["ns"].values()),"profile coverage")
    records = {(r["name"],r["seed"]):r for r in data["runs"]}
    proof = {(r["name"],r["seed"]):r for r in data["proof"]}
    require(len(records)==len(data["runs"])==len(data["proof"]) and
            records.keys()==proof.keys()=={(n,s) for n in CASES for s in SEEDS},"coverage")
    old = {(r["name"],r["seed"]):r for r in map(json.loads,(ROOT/"paper/data/main.jsonl").read_text().splitlines())}
    for key,r in records.items():
        n,s = key
        p = proof[key]
        m,k,q,rank = CASES[n]
        require(r["shape"]==[m,k] and (q,rank)==(r["q"],r["rank"]),"shape")
        if paired:
            require(r["portable"] and len(r["fixture"])==64,"portable input")
            if n in MAIN:
                require(r["masks"]==old[key]["masks"],"changed demands")
            for mode in ("native","native_independent"):
                for part in r["plans"][mode].split("+"):
                    ids,width,engine = part.split(".")
                    require(engine not in ("mm","mv"),"non-native plan")
                    if mode=="native_independent":
                        require(len(ids)==int(width),"compressed control")
            if s==SEEDS[0]:
                require(len(p["native_check"])==2 and all(0<=v<TOL for v in p["native_check"]),"native")
        elif n in MAIN:
            require(r["fixture"]==old[key]["input"] and r["masks"]==old[key]["masks"],"input mismatch")
        require(r["profile"]==p["profile"]==digest,"profile mismatch")
        plans,rounds = r["plans"],r["forward"]
        require(set(KEYS[:-1])<=plans.keys() and set(plans.values())<=r["pre"].keys(),"controls")
        require(len(rounds)==WARM+ROUNDS and all(t.keys()==r["pre"].keys() and
                all(isinstance(x,int) and x>0 for x in t.values()) for t in rounds),"forward")
        for stage in ("pre","post"):
            require(r[stage].keys()==r["pre"].keys() and all(len(e)==2 and all(0<=x<TOL for x in e)
                    for e in r[stage].values()),"numerical check")
        def price(a,w):
            return surface.prices(m,k,a,w)
        ids = "".join(map(str,range(q)))
        whole = {f"{ids}.{w}.{h}":v for w in {q,rank} for h,v in price(q,w).items()}
        require(whole.keys()<=r["pre"].keys(),"missing whole-group option")
        costs = {}
        for plan in r["pre"]:
            groups = [item.split(".") for item in plan.split("+")]
            require("".join(sorted("".join(g for g,w,h in groups)))==ids,"partition")
            costs[plan] = sum(price(len(g),int(w))[h] for g,w,h in groups)
        upper,lower = min(whole.values()),split_bound(q,rank,price)
        require(upper==p["whole_ns"] and lower==p["split_bound_ns"] and
                p["pruned"]==(upper<=lower),"bound")
        choice = plans["joint"]
        require(p["plan"]==choice and r["predicted_ns"]==p["predicted_ns"] and
                abs(costs[choice]-p["predicted_ns"])<1e-6 and
                costs[choice]<=min(costs.values())+1e-6,"price")
        if p["pruned"]:
            require(whole[choice]==upper,"invalid certificate")
        for phase in ("bound","full"):
            require(len(p[phase])==14 and min(p[phase])>0,"search time")
        if s==SEEDS[0]:
            require(len(p["check"])==2 and all(0<=x<TOL for x in p["check"]),"compiled replay")
        raw = {h:median(t[h] for t in rounds[WARM:]) for h in r["pre"]}
        r["times"] = {**raw,**{h:raw[v] for h,v in plans.items()},"best_tested":min(raw.values())}
    return records,proof


def summarize(dest,name,source):
    raw = archive(dest/f"{name}.json.gz",source)
    data,proof = replay(raw)
    print(name,"device calibration (s)",round(raw["profile"]["profile_ns"]/1e9,3))
    rows,ratios = [],{}
    for n,(m,k,q,r) in CASES.items():
        group = [data[n,s] for s in SEEDS]
        def t(key):
            return median(a["times"][key] for a in group)
        choices = {a["plans"]["joint"] for a in group}
        require(len(choices)==1,"plans differ across equal signatures")
        ratios[n] = {key:t(key)/t("joint") for key in KEYS}
        extra = ("fixed","cap6","halves")
        legs = []
        for mode in ("mm","mv","neon2","pack2"):
            for width in (q,r):
                key = "".join(map(str,range(q)))+f".{width}.{mode}"
                legs.append(f"{t(key)/1e3:.3f}" if key in group[0]["times"] else "")
        rows.append([n,m,k,q,r,choices.pop(),f"{group[0]['predicted_ns']/1e3:.3f}",
                     *[f"{t(key)/1e3:.3f}" for key in KEYS],
                     *[f"{t(key)/1e3:.3f}" if key in group[0]["times"] else "" for key in extra],
                     *legs,f"{proof[n,SEEDS[0]]['split_bound_ns']/1e3:.3f}",
                     sum(proof[n,s]["pruned"] for s in SEEDS)])
    table(dest,f"{name}.csv","case m k q rank joint predicted_us "+" ".join(h+"_us" for h in KEYS+extra)+
          " mm_q mm_r mv_q mv_r neon2_q neon2_r pack2_q pack2_r split_bound_us pruned",rows,bool(source))
    timing = []
    for q in (4,6,8):
        subset = [p for (n,_),p in proof.items() if CASES[n][2]==q]
        a,b = [[median(p[key][3:]) for p in subset] for key in ("full","bound")]
        timing.append([q,len(a),sum(p["pruned"] for p in subset),f"{median(a)/1e3:.3f}",
                       f"{median(b)/1e3:.3f}",f"{geometric_mean(x/y for x,y in zip(a,b)):.3f}"])
    table(dest,f"{name}_search.csv","q runs pruned full_us certified_us paired_gain",timing,bool(source))
    for names in (MAIN,SWEEP,LARGE):
        metrics = {h:round(geometric_mean(ratios[n][h] for n in names),5) for h in KEYS}
        print(name,len(names),metrics)
    return data


def cross_device(dest,write):
    # Same saved probe and five held-out inputs as the earlier transfer study.
    data = {(r["platform"],tuple(r["case"]),r["seed"]):r for r in map(
            json.loads,(ROOT/"paper/data/devices.jsonl").read_text().splitlines())}
    rows,gains = [],[]
    modes = ("direct","vectors","basis","split")
    for case in SHAPES:
        if case[0]!="two":
            continue
        for s in (PROBE,*TARGETS):
            require(data["m4",case,s]["sha256"]==data["shenchao",case,s]["sha256"],"transfer input")
        for dev in ("m4","shenchao"):
            probe = data[dev,case,PROBE]
            test = [data[dev,case,s] for s in TARGETS]
            for r in test:
                verify_run(r,set(modes))
            prices = [median(probe["calibration"][h][5:]) for h in modes]
            d,v,b,s = prices
            # The least-squares additive table minimizes row and column means.
            additive = 2*int(b+s<d+v)+int(v+s<d+b)
            coupled = prices.index(min(prices))
            require(modes[coupled]==probe["mode"],"probe decision")
            ns = [[median(t[h] for t in r["rounds"][5:]) for h in modes] for r in test]
            values = list(map(median,zip(*ns)))
            gains.append(values[additive]/values[coupled])
            d,v,b,s = values
            rows.append([dev,*case[1:],*[f"{x/1e3:.3f}" for x in (d,b,v,s,b-d,s-v,interaction(d,b,v,s))],
                         sum(dd<bb and vv>ss for dd,vv,bb,ss in ns),
                         modes[additive],modes[coupled],f"{gains[-1]:.5f}"])
    table(dest,"transfer.csv","device m k direct_us basis_us vectors_us split_us delta_mm_us delta_mv_us "
          "interaction_us reversals additive coupled gain",rows,write)
    print("archived 2 x 2 controls",round(geometric_mean(gains),5))


if __name__=="__main__":
    if len(sys.argv) not in (1,3):
        raise SystemExit("provide both run folders to export, or none to verify")
    sources = [Path(p) for p in sys.argv[1:]] or [None,None]
    if sources[0]:
        DEST.mkdir(exist_ok=True)
    a,b = (summarize(DEST,name,folder) for name,folder in zip(("first","repeat"),sources))
    require(all(a[i]["fixture"]==b[i]["fixture"] and a[i]["masks"]==b[i]["masks"] for i in a),
            "different replay inputs")
    cross_device(DEST,bool(sources[0]))
