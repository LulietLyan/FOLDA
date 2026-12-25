"""Verify and export the paired Apple M4 phase experiment. No private logs."""
from collections import Counter
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
from statistics import median
import sys

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT/"data/native"
ARCHIVE = DEST/"phase-m4.json.gz"
BACKENDS = ("library","scalar","native")
MODEL = {"library.upstream","library.sync128","library.joint","library.blocked",
         "scalar.joint","native.sync128","native.joint","native.blocked"}
GROUP = {b+"."+m for b in BACKENDS for m in ("joint","blocked","sync128","serial")}


def check(value,message):
    if not value:
        raise ValueError(message)


def read(root):
    def lines(name):
        return (root/name).read_text().splitlines()
    manifest = {r.split()[1]:r.split()[0] for r in lines("manifest")}
    check(any("Accelerate" in s for s in lines("blas")),"missing upstream BLAS")
    symbols = {b:[s.strip() for s in lines(b+".deps") if any(pattern in s.lower()
                for pattern in ("blas","expf","vdsp","folda_mm"))] for b in BACKENDS}
    return dict(samples=list(csv.DictReader(lines("samples.csv"))),manifest=manifest,
                markers=lines("markers"),device=lines("device"),symbols=symbols,
                before=lines("before"),after=lines("after"),groups=json.loads((root/"group.json").read_bytes()))


def report(data):
    old = json.loads(gzip.decompress((DEST/"m4-dense.json.gz").read_bytes()))
    manifest = data["manifest"]
    expected = {"qwen3-4b-f32.gguf":"16125a6e6330d64fb00a8dd26164f86cbbf69a3ae5d385967c4c2fcbc6a3fa67",
                "128.ids":"7f9a35a41be5123e14d04d693c8de25c635ec9fc6c806d911cac87ce4a93a27a",
                "512.ids":"463cd64d6c57805e7212c6a7fa3d9fda353fee7711d041ce871ed1d21311bdf9"}
    check(all(manifest[k]==v for k,v in expected.items()),"model or ids")
    symbols = data["symbols"]
    check("_folda_mm" in symbols["native"] and not any("blas" in s.lower() or "vdsp" in s.lower()
          or "vvexp" in s for s in symbols["native"]),"native binding")
    for b in BACKENDS[:2]:
        check(any("cblas_sgemm" in s for s in symbols[b]),"matrix binding")
    check("_vvexpf" in symbols["library"] and "_expf" in symbols["scalar"] and
          "_expf" in symbols["native"],"softmax binding")
    samples = data["samples"]
    check(len(samples)==80 and len(data["groups"])==2,"coverage")
    markers = []
    for r in samples:
        n,b,mode = r["n"],r["backend"],r["schedule"]
        markers.append(f'AUDIT {n} {r["rep"]} {b} {mode}')
        if mode!="upstream":
            async_mode = int(mode!="sync128")
            markers.append(f'FOLDA prefill n={n} lanes={2 if async_mode else 4} asynchronous={async_mode}')
        check(int(r["ns"])>0 and 0<=float(r["max_error"])<1.e-4 and r["top1"]=="1","prefill validation")
    check(markers==data["markers"],"unexpected custom node markers")
    table = []
    for n in (128,512):
        seq = [r for r in samples if int(r["n"])==n]
        def key(r):
            return r["backend"]+"."+r["schedule"]
        orders = [[key(r) for r in seq if int(r["rep"])==i] for i in range(-1,4)]
        check(all(Counter(block)==Counter(MODEL) for block in orders),"incomplete block")
        check(orders[0][0]=="library.upstream" and orders[1]==orders[2][::-1] and
              orders[3]==orders[4][::-1],"order")
        for name in sorted(MODEL):
            rows = [r for r in seq if key(r)==name]
            values = [int(r["ns"]) for r in rows if int(r["rep"])>=0]
            table.append(["prefill",n,name,median(values),min(values),max(values),
                          max(float(r["max_error"]) for r in rows),sum(int(r["major_faults"]) for r in rows[1:])])
        g, = [r for r in data["groups"] if r["n"]==n]
        check(g["digest"]==old["op"+str(n)]["digest"],"GQA input differs from archived fixture")
        check([s["seed"] for s in g["raw"]]==[48109,48121,48131,48157,48163],"shuffle seeds")
        for r in g["raw"]:
            check(set(r["times"])==GROUP and all(len(a)==30 and min(a)>0 for a in r["times"].values()),
                  "isolated timing")
        for name in sorted(GROUP):
            errors = g["pre"][name]+g["post"][name]
            check(len(errors)==6 and all(0<=e<1.e-4 for e in errors),"group validation")
            values = [median(r["times"][name][5:]) for r in g["raw"]]
            table.append(["group",n,name,median(values),min(values),max(values),max(errors),""])
        for scope in ("group","prefill"):
            times = {r[2]:r[3] for r in table if r[:2]==[scope,n]}
            pairs = [("library.blocked","library.joint"),("native.blocked","native.joint"),
                     ("scalar.joint","library.joint"),("native.joint","scalar.joint"),
                     ("native.sync128","native.joint")]
            if scope=="prefill":
                pairs.extend([("library.upstream",b+".joint") for b in ("library","native")])
            print(scope,n," ".join(f"{x}/{y}={times[x]/times[y]:.4f}" for x,y in pairs))
    buf = io.StringIO()
    writer = csv.writer(buf,lineterminator="\n")
    writer.writerow("scope tokens method median_ns min_ns max_ns max_abs_error timed_major_faults".split())
    writer.writerows(table)
    return buf.getvalue()


if __name__=="__main__":
    if len(sys.argv)>2:
        raise SystemExit("optional path to raw audit folder")
    source = Path(sys.argv[1]) if len(sys.argv)==2 else None
    data = read(source) if source else json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    result = report(data)
    target = DEST/"phase-m4.csv"
    if source:
        for name,value in data["manifest"].items():
            if name.startswith(("benchmarks/","experiments/","compiler/")):
                live = ROOT/name.replace("benchmarks/","experiments/",1)
                check(sha256(live.read_bytes()).hexdigest()==value,"different source "+name)
        ARCHIVE.write_bytes(gzip.compress(json.dumps(data,allow_nan=False,separators=(",",":")).encode(),mtime=0))
        target.write_bytes(result.encode())
    else:
        check(target.read_text()==result,"table differs")
