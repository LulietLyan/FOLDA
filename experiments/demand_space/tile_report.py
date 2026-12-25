"""Archive or verify fine-grained readout trials. No torch, NumPy or model needed."""
from collections import Counter
import csv
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from statistics import geometric_mean, median
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"experiments/paper"))
from protocol import MAIN, SEEDS, WARM, ROUNDS, TOL
from report import collect, table, require, output

DEST = ROOT/"data/demand_space"
PAIR = ("constrained","unconstrained")
LOCAL = ("half","stripe","fine","mixedpanels")
DERIVED = ("D18","D51")
METHODS = ("legacy","library","neon","independent","staged","global_best","immediate",
           "rank_first","auto","oracle")
MODES = ("neon1","neon2","sme1","sme2")


def inputs():
    for line in (ROOT/"data/paper/main.jsonl").read_text().splitlines():
        a = json.loads(line)
        if a["name"] in MAIN:
            yield (a["name"],a["seed"]),(a["input"],a["masks"])
    for line in (ROOT/"data/paper/projection.jsonl").read_text().splitlines():
        a = json.loads(line)
        if a["platform"]=="m4":
            name = "unconstrained" if a["name"]=="original" else a["name"]
            yield (name,a["seed"]),(a["sha256"],None)
    for line in (ROOT/"data/kernelbench/derived.jsonl").read_text().splitlines():
        a = json.loads(line)
        yield ("D"+str(a["id"]),a["seed"]),(a["inputs"],None)


def layouts(r):
    q,k = r["q"],r["shape"][1]
    plans = r["layouts"]
    require(1<=r["rank"]<=q<=6 and set(plans)<={"direct","basis","panels","slots"},"rank")
    require(("basis" in plans)==(r["rank"]<q),"global basis")
    work = {}
    expected = {"direct":"direct","vectors":"direct"}
    if "basis" in plans:
        expected["basis"] = "basis"
        if r["rank"]>1:
            expected["split"] = "basis"
    for tag,v in plans.items():
        ids,lens,s = v["indices"],v["lengths"],v["slots"]
        require(len(lens)==len(ids) and min(lens)>0 and sum(lens)==k and
                all(row==sorted(set(row)) and set(row)<=set(range(q)) for row in ids),"panel bounds")
        work[tag] = sum(n*len(row) for n,row in zip(lens,ids))
        require(bool(s)==(tag=="slots"),"slot flag")
        if tag in ("direct","basis"):
            require(lens==[k] and len(ids[0])==(q if tag=="direct" else r["rank"]),"whole")
        if s:
            mapping = v["map"]
            require(plans["panels"]["indices"]==ids and plans["panels"]["lengths"]==lens and
                    all(n%32==0 for n in lens) and [len(x) for x in mapping]==[len(x) for x in ids] and
                    0<s<=16 and set(sum(mapping,[]))==set(range(s)) and s<sum(map(len,ids)),"routing")
        decoder = q*(s if s else sum(len(row) for row in ids if len(row)<q))
        desc = 32*(len(ids)+1) if s else 8*len(ids)
        require(v["macs"]==work[tag]+decoder and v["bytes"]==8*(q+v["macs"])+desc,"packing")
        for mode in MODES:
            if int(mode[-1])*s<=16:
                expected[tag+"."+mode] = tag
    if r["name"] in LOCAL:
        require(q==r["rank"]==4 and k==4096 and r["shape"][0]==128,"structured shape")
        lengths = {"half":[2048]*2,"stripe":[256]*16,"fine":[64]*64,"mixedpanels":[256]*8+[2048]}
        require(plans["panels"]["lengths"]==lengths[r["name"]] and
                work["panels"]==(12288 if r["name"]=="mixedpanels" else 8192),"local ranks")
    # All original partition searches in this batch picked one full group.
    for name,tokens in r["legacy"].items():
        require(len(tokens)==1 and tokens[0][1:]=="".join(map(str,range(q))) and
                r["incumbent"][name]==dict(d="direct",v="vectors",s="split",b="basis")[tokens[0][0]],
                "incumbent")
    require(expected==r["groups"],"candidate coverage")
    return work


def verify(r,original):
    name,seed = r["name"],r["seed"]
    if name not in LOCAL:
        key = "input" if name in DERIVED else "fixture"
        require((r[key],r.get("masks"))==original[name,seed],"input/weight mismatch")
    if name in MAIN:
        _,m,k,q,rank = MAIN[name]
        require([m,k]==r["shape"] and (q,rank)==(r["q"],r["rank"]),"controlled fixture")
    require(all(r[k+"_ns"]>0 for k in ("prepare","legacy","lower","calibration")),"preparation")
    work = layouts(r)
    g,cal,rounds = r["groups"],r["calibration"],r["forward"]
    require(g.keys()==cal.keys() and all(len(v)==26 and all(type(x) is int and x>0 for x in v)
                                         for v in cal.values()),"pilot")
    require(len(rounds)==WARM+ROUNDS and all(t.keys()==g.keys() and
            all(type(v) is int and v>0 for v in t.values()) for t in rounds),"timing")
    for stage in ("pre","post"):
        require(g.keys()==r[stage].keys(),"missing check")
        for fp32,fp64 in r[stage].values():
            require(0<=fp64<TOL and 0<=fp32<float("inf") and
                    (fp32<TOL)==(name!="D18"),"changed qualification")
    def pick(allowed):
        return min((k for k in g if allowed(k)),key=lambda k:median(cal[k][5:]))
    base = pick(lambda k:"." not in k)
    choices = dict(legacy=r["incumbent"]["folda"],library=base,
        neon=pick(lambda k:".sme" not in k),independent=pick(lambda k:g[k]=="direct"),
        staged=pick(lambda k:g[k]==g[base]),global_best=pick(lambda k:g[k] in ("basis","direct")),
        immediate=pick(lambda k:g[k]!="slots"),auto=pick(lambda k:True))
    require(choices==r["plans"],"pilot choice")
    # A stronger staged control fixes the fewest input-weight products, then
    # tunes ALL tied implementations (including deferred recovery).
    choices["rank_first"] = pick(lambda k:work[g[k]]==min(work.values()))
    raw = {k:median(t[k] for t in rounds[WARM:]) for k in g}
    choices["oracle"] = min(raw,key=raw.get)
    return {**raw,**{k:raw[v] for k,v in choices.items()}}


def weights(source,tag,k,ff):
    path = DEST/f"tiles{tag}.csv"
    if source:
        output(path,(source/path.name).read_text(),True)
    with path.open() as f:
        data = list(csv.DictReader(f))
    shapes = dict(attn_q=4096,attn_k=1024,attn_v=1024,ffn_gate=ff,ffn_up=ff)
    require([(int(r["layer"]),r["projection"]) for r in data]==
            [(i,n) for i in range(36) for n in shapes],"weight coverage")
    counts = Counter()
    for r in data:
        m = shapes[r["projection"]]
        require(int(r["m"])==m and int(r["k"])==k and len(bytes.fromhex(r["bf16_sha256"]))==32,
                "weight identity")
        n = {key:int(r[key]) for key in ("tiles","first","later",*(f"exact{i}" for i in range(5)))}
        require(min(n.values())>=0 and n["tiles"]==m*k//256==n["first"]+n["later"] and
                sum(n.values())==2*n["tiles"],"rank counts")
        counts.update(n)
    print(f"Qwen3-{tag}: {counts['tiles']} full tiles, {counts['later']} needed a later minor")


def main(source=None):
    if source:
        for item in (source/"tiles.sha256").read_text().splitlines():
            digest,path = item.split()
            buf = (source/path).read_bytes() if (source/path).is_file() else None
            if path.startswith(("compiler/","benchmarks/","experiments/")):
                live = ROOT/path.replace("benchmarks/","experiments/",1)
                buf = live.read_bytes().replace(b"\r\n",b"\n")
            if path!="tiles.dylib":
                require(buf is not None and sha256(buf).hexdigest()==digest,path)
    records = collect(DEST/"tiles.jsonl",[(source/"raw",None)] if source else None,
                      lambda r:(r["name"],r["seed"]))
    names = (*MAIN,*PAIR,*LOCAL,*DERIVED)
    def seeds(n):
        return (127,331,659) if n in DERIVED else SEEDS
    require(set(records)=={(n,s) for n in names for s in seeds(n)},"seed coverage")
    original = dict(inputs())
    times = {key:verify(r,original) for key,r in records.items()}
    rows,controls,ratios = [],[],{}
    def us(v):
        return f"{v/1000:.3f}"
    for n in names:
        keys = [(n,s) for s in seeds(n)]
        runs = [records[key] for key in keys]
        valid = n!="D18"
        def mid(k):
            return median(times[key][k] for key in keys)
        prep = [r["lower_ns"]+r["calibration_ns"] for r in runs]
        diff = [times[key]["legacy"]-times[key]["auto"] for key in keys]
        # Incremental measured intervals only. FX graph wrappers and reference
        # runs are outside these intervals. Do not count the old search twice.
        cross = [ceil(p/d) for p,d in zip(prep,diff) if d>0]
        errors = [max(e[j] for r in runs for stage in ("pre","post") for e in r[stage].values())
                  for j in range(2)]
        gains = ("legacy","independent","staged","global_best","immediate","rank_first","neon")
        if valid:
            ratios[n] = {k:mid(k)/mid("auto") for k in gains}
        rows.append([n,len(keys),int(valid),*map(lambda e:f"{e:.9g}",errors),
            *([us(mid(k)) for k in METHODS] if valid else [""]*len(METHODS)),
            *([f"{ratios[n][k]:.5f}" for k in gains] if valid else [""]*len(gains)),
            f"{median(prep)/1e6:.3f}",median(cross) if valid and len(cross)==len(keys) else "",
            sum(times[k]["auto"]==times[k]["oracle"] for k in keys) if valid else ""])
        if n in LOCAL:
            for tag,v in runs[0]["layouts"].items():
                controls.append([n,tag,len(v["indices"]),v["slots"],v["macs"],v["bytes"],
                    *[us(mid(tag+"."+mode)) for mode in MODES]])
    header = ("name seeds pass max_fp32 max_fp64 "+" ".join(k+"_us" for k in METHODS)+
              " "+" ".join(k+"_over_auto" for k in gains)+" added_ms partial_break_even oracle_hits")
    table(DEST,"tiles.csv",header,rows,bool(source))
    table(DEST,"tile_controls.csv","name layout panels slots macs packed_bytes "+" ".join(
          k+"_us" for k in MODES),controls,bool(source))
    for group in (MAIN,LOCAL):
        print(len(group),"synthetic cases", {k:round(geometric_mean(ratios[n][k] for n in group),5)
                                              for k in gains})
    for args in [("4b",2560,9728),("8b",4096,12288)]:
        weights(source,*args)


if __name__=="__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else None)
