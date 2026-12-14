"""Verify completeness and aggregate randomized full forwards by process."""
import csv
import json
from pathlib import Path
from statistics import median
import sys


def summarize(root):
    runs = [json.loads(p.read_text()) for p in sorted((root/"raw").glob("*.json"))]
    phase = runs[0]["phase"]
    expected = [127,331,659] if phase=="screen" else [211,463,907,1187,1367]
    if phase=="flow":
        expected = [223,431,761,1087,1423]
    assert sorted(r["seed"] for r in runs)==expected and len({r["pid"] for r in runs})==len(expected)
    names = sorted(runs[0]["tests"][0]["error"])
    shapes = sorted(t["shape"] for t in runs[0]["tests"])
    assert len(shapes)==dict(screen=5,verify=7,flow=6)[phase]
    for r in runs:
        assert phase==r["phase"] and sorted(t["shape"] for t in r["tests"])==shapes
        for t in r["tests"]:
            assert len(t["rounds"])==(9 if phase=="screen" else 15)
            assert sorted(t["error"])==names and all(sorted(rd)==names for rd in t["rounds"])
            if phase=="flow":
                plans = t["plans"]
                assert plans["flow"]["score_bytes"]<=plans["fixed"]["score_bytes"]
                assert plans["flow"]["tiles"]==plans["flow_sync"]["tiles"]
            if phase=="verify":
                plans=t["plans"]
                assert plans["joint"]["score_bytes"]<=plans["fixed"]["score_bytes"]
                assert plans["joint"]["tiles"]==plans["joint_sync"]["tiles"]
                assert plans["sync3"]["tiles"]==plans["pipe"]["tiles"]
    for shape in shapes:
        tests = [next(t for t in r["tests"] if t["shape"]==shape)
                 for r in sorted(runs,key=lambda r:r["seed"])]
        times = {n:[median(rd[n] for rd in t["rounds"][3:])/1e6 for t in tests] for n in names}
        for n in names:
            errors = [t["error"][n] for t in tests]
            assert all(0 <= e < 1e-4 for e in errors)
            p = tests[0]["plans"].get(n)
            def profile(index):
                return median(median(z[index] for z in t["plans"][n]["profile"])
                              for t in tests)/1e6 if p else None
            row = dict(zip(("tokens","heads","kv","dim","window"),shape))
            row.update(method=n, ms=median(times[n]), max_abs=max(errors),
                       first_ms=median(t["first"][n] for t in tests)/1e6,
                       process_ms="|".join(map(str,times[n])), wait_ms=profile(2),
                       score_ms=profile(0),submit_ms=profile(1),value_ms=profile(3),pack_ms=profile(4),
                       plan_ms=median(t["plans"][n]["plan_ns"] for t in tests)/1e6 if p else None,
                       workspace=p["work_bytes"] if p else None, score_bytes=p.get("score_bytes") if p else None,
                       blocks=len(p["tiles"]) if p else None, cells=p["cells"] if p else None,
                       useful=tests[0]["visible"])
            for baseline in ("fixed","acc","sync3","joint_sync","half","pipe","flow_sync","joint"):
                if baseline in times:
                    row["vs_"+baseline] = median(times[baseline])/row["ms"]
                    row["wins_"+baseline] = sum(x<y for x,y in zip(times[n],times[baseline]))
            yield row


if __name__=="__main__":
    root = Path(sys.argv[1])
    rows = list(summarize(root))
    with (root/"summary.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print(root, len(rows), "comparisons. Worst absolute error", max(row["max_abs"] for row in rows))
