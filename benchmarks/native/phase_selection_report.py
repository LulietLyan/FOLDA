"""Recreate selection from independent single-group calibration and check the frozen run."""
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
from statistics import median
import sys

from phase_report import ARCHIVE,ROOT,DEST,check
sys.path.insert(0,str(ROOT/"compiler/folda"))
from group_schedule import select,candidates
sys.path.insert(0,str(ROOT/"benchmarks/pipeline"))
from inject import emit

RAW = DEST/"phase-selection.json.gz"
METHODS = {"library.upstream","native.joint","native.wave","native.sync128","native.auto"}


def load(folder):
    manifest = {r.split()[1]:r.split()[0] for r in (folder/"manifest").read_text().splitlines()}
    data = dict(manifest=manifest,samples=list(csv.DictReader((folder/"samples.csv").read_text().splitlines())))
    for name in ("markers","before","after"):
        data[name] = (folder/name).read_text().splitlines()
    for name in ("prices","policy"):
        raw = (folder/(name+".json")).read_bytes()
        check(sha256(raw).hexdigest()==manifest["selection/"+name+".json"],"frozen inputs")
        data[name] = json.loads(raw)
    return data


def report(data):
    original = json.loads(gzip.decompress(ARCHIVE.read_bytes()))
    src = ROOT/"benchmarks/native/schedules.json"
    tests = json.loads(src.read_bytes())["tests"]
    policy = data["policy"]
    check(data["prices"]["binary"]==original["manifest"]["build/bin/libllama.dylib"],"pricing binary")
    for lib in ("libggml-blas","libggml-cpu"):
        key = "build/bin/"+lib+".dylib"
        check(data["manifest"][key]==original["manifest"][key],"upstream changed")
    check(sha256(emit(src,policy).encode()).hexdigest()==data["manifest"]["llama-src/src/schedules.inc"],
          "emitted dispatch")
    table = []
    samples = data["samples"]
    check(len(samples)==50,"sample count")
    expected = []
    for row in samples:
        n,b,mode = row["n"],row["backend"],row["schedule"]
        expected.append(f'AUDIT {n} {row["rep"]} {b} {mode}')
        if mode=="auto":
            mode = policy["choices"][n]
        if mode!="upstream":
            flag = int(mode!="sync128")
            expected.append(f'FOLDA prefill n={n} lanes={2 if flag else 4} asynchronous={flag}')
        check(int(row["ns"])>0 and 0<=float(row["max_error"])<1.e-4 and row["top1"]=="1","logit errors")
    check(expected==data["markers"],"wrong execution path")
    for n in (128,512):
        test, = [t for t in tests if len(t["shape"])==5 and t["shape"][0]==n]
        record, = [r for r in data["prices"]["records"] if r["n"]==n]
        group, = [r for r in original["groups"] if r["n"]==n]
        check(record["digest"]==group["digest"],"calibration input changed")
        check([s["seed"] for s in record["raw"]]==[50207,50221,50227],"shuffle seeds")
        for s in record["raw"]:
            check(set(s["times"])==METHODS-{"library.upstream","native.auto"} and
                  all(len(seq)==30 and min(seq)>0 for seq in s["times"].values()),"timing coverage")
        menu = list(candidates(test,record))
        single,layer = select(menu,1,4),select(menu,8,4)
        choice = layer["choice"]
        check(single==record["single"] and layer==record["layer"] and policy["choices"][str(n)]==choice,
              "mismatched selection")
        rows = [r for r in samples if int(r["n"])==n]
        by_rep = [[r["backend"]+"."+r["schedule"] for r in rows if int(r["rep"])==rep]
                  for rep in range(-1,4)]
        check(all(set(group)==METHODS and len(group)==5 for group in by_rep) and
              by_rep[0][0]=="library.upstream" and by_rep[1]==by_rep[2][::-1] and
              by_rep[3]==by_rep[4][::-1],"balanced order")
        def ns(mode):
            return [int(r["ns"]) for r in rows if r["schedule"]==mode and int(r["rep"])>=0]
        base,sync,joint,wave,auto = [median(ns(mode)) for mode in ("upstream","sync128","joint","wave","auto")]
        best = min((c.name for c in menu),key=lambda name:median(ns(name)))
        table.append([n,single["choice"],choice,best,record["calibration_ns"],record["solve_ns"],
                      base,sync,joint,wave,auto,round(base/auto,6),round(joint/auto,6),
                      round(auto/median(ns(best)),6),max(float(r["max_error"]) for r in rows),
                      sum(int(r["major_faults"]) for r in rows if int(r["rep"])>=0)])
        print("Qwen3-4B",n,"selected",choice,"best",best,"vs upstream",round(base/auto,4),
              "vs forced joint",round(joint/auto,4))
    buf = io.StringIO()
    w = csv.writer(buf,lineterminator="\n")
    w.writerow("tokens single choice fastest calibration_ns solve_ns upstream_ns sync128_ns joint_ns wave_ns "
               "auto_ns vs_upstream vs_joint auto_over_fastest max_abs_error timed_major_faults".split())
    w.writerows(table)
    return buf.getvalue().splitlines()


if __name__=="__main__":
    if len(sys.argv) not in (1,2):
        raise SystemExit("optional parent of selection and repeat/selection")
    folder = Path(sys.argv[1]) if len(sys.argv)==2 else None
    if folder:
        data = load(folder/"selection")
        second = load(folder/"repeat/selection")
        for key in ("manifest","policy","prices"):
            check(data[key]==second.pop(key),"repetition changed "+key)
        data["repeat"] = second
    else:
        data = json.loads(gzip.decompress(RAW.read_bytes()))
    first = report(data)
    second = report(dict(data,**data["repeat"]))
    result = "run,"+first[0]+"\n"
    for name,lines in (("first",first),("repeat",second)):
        result += "".join(name+","+row+"\n" for row in lines[1:])
    csvfile = DEST/"phase-selection.csv"
    if folder:
        RAW.write_bytes(gzip.compress(json.dumps(data,allow_nan=False,separators=(",",":")).encode(),mtime=0))
        csvfile.write_bytes(result.encode())
    else:
        check(csvfile.read_text()==result,"summary differs")
