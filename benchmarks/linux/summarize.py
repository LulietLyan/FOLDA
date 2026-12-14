"""Recompute median full-forward latencies from three isolated processes."""
from pathlib import Path
import json, csv, sys
from statistics import median

root=Path(sys.argv[1])
records=[json.loads((root/f'run-{seed}.json').read_text()) for seed in (151,383,751)]
assert len(set(r['pid'] for r in records))==3
assert all([t["m"] for t in r["tests"]]==[2048,1] for r in records)
rows=[]
for group in zip(*(r["tests"] for r in records)):
    timings={}
    for method in sorted(group[0]["errors"]):
        values=[median(t[method] for t in rec["rounds"][3:])/1e6 for rec in group]
        timings[method]=median(values)
        worst=max(max(rec["errors"][method][k] for k in ("fp32","fp64")) for rec in group)
        rows.append(dict(m=group[0]["m"],method=method,ms=timings[method],max_abs=worst,
                         passed=worst<1e-4,process_ms="|".join(map(str,values))))
with (root/"summary.csv").open("w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
print("Static preparation (ms)",median(r["prepare_ns"] for r in records)/1e6)
