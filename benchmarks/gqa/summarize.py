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
    if phase=="pilot":
        expected = [1613,1901,2099]
    if phase=="holdout":
        expected = [2621,2819,3011,3203,3529]
    if phase=="ablate":
        expected = [4021,4211,4421,4621,4861]
    assert sorted(r["seed"] for r in runs)==expected and len({r["pid"] for r in runs})==len(expected)
    names_by_shape = {tuple(t["shape"]): sorted(t["error"]) for t in runs[0]["tests"]}
    shapes = sorted(t["shape"] for t in runs[0]["tests"])
    assert len(shapes)==len(names_by_shape)==dict(screen=5,verify=7,flow=6,pilot=5,holdout=8,ablate=5)[phase]
    for r in runs:
        assert phase==r["phase"] and sorted(t["shape"] for t in r["tests"])==shapes
        for t in r["tests"]:
            names = names_by_shape[tuple(t["shape"])]
            assert len(t["rounds"])==(9 if phase in ("screen","pilot") else 15)
            if phase=="ablate":
                assert t["bitwise"] and set(names)=={"whole","staged","distinct","recycle","stream"}
                for n in names:
                    assert t["plans"][n]["tiles"]==t["plans"]["whole"]["tiles"]
                assert t["plans"]["staged"]["events"]==t["plans"]["distinct"]["events"]==t["plans"]["recycle"]["events"]
            if phase=="holdout":
                tokens,g,s,_,_ = t["shape"]
                controls = {"half","pipe","acc_pipe","acc_half","whole","queued","early","cap","stream","s16"}
                if tokens*g*s<=2**27:
                    controls.add("torch")
                assert set(names)==controls and t["bitwise"]
                for m in ("cap","stream"):
                    assert t["plans"][m]["pack_bytes"] <= 2**20
                    assert t["plans"][m]["work_bytes"] <= t["plans"]["whole"]["work_bytes"]
                for m in ("queued","early","cap","stream","s16","half"):
                    assert t["plans"][m]["tiles"] == t["plans"]["whole"]["tiles"]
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
        names = names_by_shape[tuple(shape)]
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
            if phase in ("pilot","holdout","ablate"):
                row["transpose_bytes"] = p.get("pack_bytes") if p else None
                row["pv_calls"] = sum(op[0]==3 for op in p["events"]) if p else None
            for baseline in ("staged","distinct","recycle","whole","s16","queued","early","cap","acc_pipe","acc_half","fixed","acc","sync3","joint_sync","half","pipe","flow_sync","joint"):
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
