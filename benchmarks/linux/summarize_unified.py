"""Check every method, seed, trial and shape. Report full-forward timings in us."""
import csv
import json
from pathlib import Path
from statistics import median
import sys


def rows(root):
    runs = []
    cases = ["kb51", "dense1", "dense2", "csr1", "csr2"]
    for seed in (2081, 2441, 2801):
        r = json.loads((root / f"run-{seed}.json").read_text())
        assert r["seed"] == seed
        assert sorted(t["case"] for t in r["tests"]) == sorted(cases)
        runs.append(r)
    assert len({r["pid"] for r in runs}) == 3
    assert len({r["threads"] for r in runs}) == 1
    for label in cases:
        tests = [next(t for t in r["tests"] if t["case"] == label) for r in runs]
        names = ["original", "demand"]
        if label.startswith("csr"):
            names.append("scorch_matmul")
        if label == "kb51":
            names.extend(["relax", "relax_dot"])
        for t in tests:
            assert t["statistics"] == (2 if label.endswith("2") else 1)
            assert len(t["rounds"]) == 18 and set(t["errors"]) == set(names)
            assert all(set(rd) == set(names) for rd in t["rounds"])
        for name in names:
            errors = [t["errors"][name] for t in tests]
            worst = max(max(e["fp32"], e["fp64"]) for e in errors)
            valid = all(e["passed"] for e in errors) and worst < 1e-4
            per = [median(rd[name] for rd in t["rounds"][3:])/1000 for t in tests]
            yield dict(case=label, method=name, passed=valid, max_abs=worst,
                       build_prepare_us=median(t["build_prepare_ns"] for t in tests)/1000
                       if name in ("demand", "relax_dot") else None,
                       relax_compile_us=median(t[name+"_compile_ns"] for t in tests)/1000
                       if name.startswith("relax") else None,
                       first_us=median(t["first_ns"][name] for t in tests)/1000,
                       steady_us=median(per) if valid else None, process_us="|".join(map(str, per)))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    data = list(rows(root))
    with (root / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=data[0])
        writer.writeheader()
        writer.writerows(data)
    print(root, sum(r["passed"] for r in data), "/", len(data),
          "passed, worst absolute error", max(r["max_abs"] for r in data))
