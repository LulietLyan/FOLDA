"""Aggregate independent M4 processes. Validate all methods and trials."""
import csv
import json
from pathlib import Path
from statistics import median, geometric_mean
import sys

root=Path(sys.argv[1])
seeds=[701,1031,1231,1543,1853]
runs=[json.loads((root/f"raw/{s}.json").read_text()) for s in seeds]
assert [r["seed"] for r in runs]==seeds and len({r["pid"] for r in runs})==5
names=["whole","distinct","reuse","late","barrier","accelerate"]
shapes=sorted(t["shape"] for t in runs[0]["tests"])
assert len(shapes)==6 and all(sorted(t["shape"] for t in r["tests"])==shapes for r in runs)
rows=[]
for shape in shapes:
    batch=[next(t for t in r["tests"] if t["shape"]==shape) for r in runs]
    for t in batch:
        assert len(t["rounds"])==20 and all(set(rd)==set(names) for rd in t["rounds"])
        assert t["plans"]["reuse"]["slots"]==1 and t["plans"]["late"]["slots"]==2
        assert t["plans"]["barrier"]["slots"]==shape[0]//16
        assert [z[:3] for z in t["plans"]["distinct"]["steps"]]==[z[:3] for z in t["plans"]["reuse"]["steps"]]
    times={n:[median(rd[n] for rd in t["rounds"][5:])/1e6 for t in batch] for n in names}
    for n in names:
        worst=max(t["errors"][n] for t in batch)
        assert worst<1e-4
        rows.append(dict(m=shape[0],k=shape[1],n=shape[2],method=n,
                         ms=median(times[n]),bytes=batch[0]["plans"][n]["bytes"],max_abs=worst,
                         first_ms=median(t["first_ns"][n] for t in batch)/1e6,
                         plan_us=median(t["plans"][n]["plan_ns"] for t in batch)/1e3,
                         weight_ms=median(t["prepare_ns"] for t in batch)/1e6 if n!="accelerate" else 0,
                         process_ms="|".join(map(str,times[n]))))
    print(shape,*(round(median(times[n]),3) for n in names),
          sum(x<y for x,y in zip(times["reuse"],times["distinct"])))
with (root/"summary.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
print("worst error",max(r["max_abs"] for r in rows))
for method in names:
    print(method,round(geometric_mean(r["ms"] for r in rows if r["method"]==method)/
                       geometric_mean(r["ms"] for r in rows if r["method"]=="reuse"),4))
