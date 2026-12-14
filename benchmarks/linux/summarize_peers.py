"""Summarize three processes by shape and method, retaining failed comparisons."""
import csv
import json
import math
from pathlib import Path
from statistics import median
import sys


def key(t):
    return t["m"], t.get("density")


def error(x):
    if isinstance(x, dict):
        return max(x["fp32"], x["fp64"]) if x["passed"] else math.inf
    return x if isinstance(x, (int, float)) and math.isfinite(x) else math.inf


def summarize(root):
    runs = []
    verify = (root / "run-1019.json").exists()
    seeds = (1019, 1223, 1549) if verify else (151, 383, 751)
    assert {p.name for p in root.glob("run-*.json")} == {f"run-{s}.json" for s in seeds}
    for seed in seeds:
        run = json.loads((root / f"run-{seed}.json").read_text())
        assert run["seed"] == seed and run["threads"] > 0
        assert run.get("phase", "screen") == ("verify" if verify else "screen")
        runs.append(run)
    assert len({r["pid"] for r in runs}) == 3
    assert len({r["threads"] for r in runs}) == 1
    sparse = "density" in runs[0]["tests"][0]
    if sparse:
        keys = [(m, d) for m in (1, 256) for d in (.001, .01, .1)]
        methods = ["folda", "einsum", "staged", "matmul", "factored"]
    else:
        keys = [(m, None) for m in (1, 64, 2048)]
        methods = ["folda", "reuse", "relax", "relax_dot"]
    for run in runs:
        assert sorted(map(key, run["tests"])) == keys
        for t in run["tests"]:
            assert len(t["rounds"]) == (18 if verify else 8) and set(t["errors"]) == set(methods)
    for m, density in keys:
        data = [next(t for t in r["tests"] if key(t) == (m, density)) for r in runs]
        for name in methods:
            worst = max(error(t["errors"][name]) for t in data)
            row = dict(m=m, density=density, method=name, max_abs=worst, passed=worst < 1e-4,
                       prep_us=0, compile_us=None, first_us=None, steady_us=None, process_us=None)
            if sparse:
                if name != "matmul":
                    field = "folda_prep_ns" if name in ("factored", "folda") else "scorch_prep_ns"
                    row["prep_us"] = median(t[field] for t in data)/1000
            else:
                if name != "relax":
                    row["prep_us"] = median(r["prep_ns"] for r in runs)/1000
                if name.startswith("relax"):
                    row["compile_us"] = median(r["compile_ns"][name+str(m)] for r in runs)/1000
            if row["passed"]:
                values = [median(rd[name] for rd in t["rounds"][3:])/1000 for t in data]
                row["first_us"] = median(t["first_ns"][name] for t in data)/1000
                row["steady_us"] = median(values)
                row["process_us"] = "|".join(map(str, values))
            yield row


if __name__ == "__main__":
    root = Path(sys.argv[1])
    rows = list(summarize(root))
    with (root / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(root, sum(r["passed"] for r in rows), "/", len(rows), "passed",
          "worst absolute error", max(r["max_abs"] for r in rows))
