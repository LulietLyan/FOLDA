"""Validate the full grid before exporting any comparisons."""
import csv
import json
from pathlib import Path
from statistics import median, geometric_mean
import sys

from cases import SEEDS, SHAPES, ROUNDS, methods, BUDGET


def check_pair(plans, rms):
    a, b = plans["fit"], plans["wait"]
    assert a["extent"] == b["extent"] <= BUDGET
    submit, join = (-1, -2) if rms else (1, 2)
    def trace(p):
        offsets = p.get("offsets", [None]*len(p["steps"]))
        assert len(offsets) == len(p["steps"])
        return [(s, o) for s, o in zip(p["steps"], offsets) if s[0] != join]
    assert trace(a) == trace(b)
    for i, s in enumerate(b["steps"]):
        if s[0] == submit:
            assert b["steps"][i+1][:2] == [join, s[1]]
    if rms:
        assert [s[:3] for s in a["steps"]] == [s[:3] for s in plans["fresh"]["steps"]]
    else:
        assert plans["p128"]["steps"] == plans["compact"]["steps"]
        assert plans["p128"]["extent"] >= plans["compact"]["extent"]


def check_load(root, runs):
    path = root/"raw/load.txt"
    if not path.exists():
        print("no load trace")
        return
    samples = [line.split() for line in path.read_text().splitlines()]
    worst = {r["seed"]: max(float(top) for _, pid, top, _ in samples
                            if int(pid) == r["pid"]) for r in runs}
    print("peak external process CPU (%)", worst)
    if max(worst.values()) >= 100:
        print("CONTENDED: retain this batch for diagnosis")


def comparisons(root, rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["kind"], row["shape"]), {})[row["method"]] = row
    pairs = []
    for (kind, shape), table in groups.items():
        a = table["fit"]
        for name, b in table.items():
            if name == "fit":
                continue
            proc = [float(y)/float(x) for x, y in zip(a["process_ms"].split("|"),
                                                       b["process_ms"].split("|"))]
            pairs.append(dict(kind=kind, shape=shape, baseline=name, ratio=b["ms"]/a["ms"],
                              wins=sum(v > 1 for v in proc), worst=min(proc), best=max(proc)))
    with (root/"pairs.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=pairs[0])
        out.writeheader()
        out.writerows(pairs)
    for kind in ("rms", "gqa"):
        subset = [r for r in pairs if r["kind"] == kind]
        for n in dict.fromkeys(r["baseline"] for r in subset):
            group = [r for r in subset if r["baseline"] == n]
            print(kind, "fit vs", n, round(geometric_mean(r["ratio"] for r in group), 4),
                  "shapes won", sum(r["ratio"] > 1 for r in group),
                  "wins in every process", sum(r["worst"] > 1 for r in group))


def pressure_check(plans):
    reference = plans["low"]
    for name in ("low", "recent", "ring", "pair", "small"):
        p = plans[name]
        assert p["work_bytes"] == reference["work_bytes"]
        stressed = name in ("low", "recent", "ring")
        if stressed:
            assert p["steps"] == reference["steps"] and p["tiles"] == reference["tiles"]
        cap = p["capacity"]
        tmp = 3*reference["capacity"]
        active, releases = {}, {}
        peak = 0
        assert len(p["offsets"]) == len(p["steps"])
        for z, ((op, i, r, m), (base, packed)) in enumerate(zip(p["steps"], p["offsets"])):
            assert base % cap == 0 and 0 <= base <= tmp-cap
            slot = base//cap
            if op == 0:
                assert slot not in active.values()
                free = set(range(3)) - set(active.values())
                if name == "recent":
                    assert slot == min(free, key=lambda a: (-releases.get(a, -1), a))
                elif name == "ring":
                    assert slot == i%3
                else:
                    assert slot == min(free)
                active[i] = slot
                peak = max(peak, len(active))
            assert active[i] == slot
            if op == 3:
                assert packed == tmp
                if r+m == p["tiles"][i][1]:
                    releases[active.pop(i)] = z
        assert not active and peak == (3 if stressed else 2)


def summarize(root):
    files = sorted((root/"raw").glob("*.json"), key=lambda f: int(f.stem))
    runs = [json.loads(f.read_text()) for f in files]
    phase = runs[0]["phase"]
    seeds = SEEDS[phase]
    assert [r["seed"] for r in runs] == seeds
    assert len({r["pid"] for r in runs}) == len(seeds)
    check_load(root, runs)
    warm, count = ROUNDS[phase]
    for r in runs:
        assert r["phase"] == phase
        assert sorted(tuple(t["shape"]) for t in r["tests"]) == sorted(SHAPES[phase])
    rows = []
    for shape in SHAPES[phase]:
        tests = [next(t for t in r["tests"] if tuple(t["shape"]) == shape) for r in runs]
        names = list(methods(shape, phase))
        for t in tests:
            assert t["bitwise"] and len(t["rounds"]) == warm+count
            assert set(t["plans"]) == set(t["error"]) == set(names)
            assert all(0 <= x < 1e-4 for x in t["error"].values())
            assert all(set(rd) == set(names) and min(rd.values()) > 0
                       for rd in [t["first"], *t["rounds"]])
            if phase == "pressure":
                pressure_check(t["plans"])
            if phase == "period":
                def counts(name):
                    p = t["plans"][name]
                    assert p["steps"] == t["plans"]["three"]["steps"]
                    return sorted((i//4, a, tuple(p["tiles"][i][1:]))
                                  for (op, i, _, _), (a, _) in zip(p["steps"], p["offsets"])
                                  if op == 0)
                assert counts("three") == counts("uneven")
            if phase == "address":
                ref = t["plans"]["first"]
                for n, p in t["plans"].items():
                    assert p["steps"] == ref["steps"] and p["tiles"] == ref["tiles"]
                    assert p["work_bytes"] == ref["work_bytes"]
                    for step, offsets in zip(p["steps"], p["offsets"]):
                        op, i = step[:2]
                        cap = p["capacity"]
                        if n != "first" and op == 3:
                            assert offsets[1] == 3*cap
                        if n in ("gap", "two", "three"):
                            assert offsets[0] == cap*(i%(3 if n == "three" else 2))*(2 if n == "gap" else 1)
            if phase in ("verify", "revisit"):
                check_pair(t["plans"], len(shape) == 3)
            if len(shape) == 3:
                a, b = (t["plans"][n] for n in ("distinct", "s16"))
                assert [s[:3] for s in a["steps"]] == [s[:3] for s in b["steps"]]
                assert a["peak"] == b["peak"] == b["extent"] == 16*shape[1]*4
        times = {n: [median(rd[n] for rd in t["rounds"][warm:])/1e6
                     for t in tests] for n in names}
        print(shape, " ".join(f"{n} {median(v):.4f}" for n, v in times.items()))
        if phase == "pressure":
            for n in ("low", "ring", "pair", "small", "acc128"):
                print("recent vs", n, "reduction", 1-median(times["recent"])/median(times[n]),
                      "wins", sum(x < y for x, y in zip(times["recent"], times[n])))
        if phase in ("address", "period"):
            pairs = ([("three", "gap"), ("gap", "two"), ("first", "fixed_tmp")]
                     if phase == "address" else [("three", "uneven"), ("three", "gap")])
            for base, target in pairs:
                print(target, "vs", base, "reduction", 1-median(times[target])/median(times[base]),
                      "wins", sum(x < y for x, y in zip(times[target], times[base])))
        for n in names:
            plans = [t["plans"][n] for t in tests]
            p = plans[0]
            row = dict(kind="rms" if len(shape) == 3 else "gqa", shape="x".join(map(str, shape)),
                       method=n, ms=median(times[n]), work_bytes=p["work_bytes"],
                       block=p.get("block"), ahead=p.get("ahead"),
                       peak_bytes=p.get("peak"), extent_bytes=p.get("extent"),
                       gap_events=median(p["gaps"]) if p.get("gaps") else None,
                       max_abs=max(t["error"][n] for t in tests),
                       first_ms=median(t["first"][n] for t in tests)/1e6,
                       plan_us=median(q["plan_ns"] for q in plans)/1e3,
                       prepare_ms=0 if n.startswith("acc") else median(t["prepare_ns"] for t in tests)/1e6,
                       process_ms="|".join(map(str, times[n])))
            rows.append(row)
    with (root/"summary.csv").open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)
    if phase in ("verify", "revisit"):
        comparisons(root, rows)
    for kind in ("rms", "gqa"):
        subset = [r for r in rows if r["kind"] == kind]
        if not subset:
            continue
        names = dict.fromkeys(r["method"] for r in subset)
        print(kind, "max_abs", max(r["max_abs"] for r in subset))
        base = {"address": "first", "period": "three", "pressure": "recent"}.get(
            phase, "accelerate" if kind == "rms" else "old")
        gm = {n: geometric_mean(r["ms"] for r in subset if r["method"] == n) for n in names}
        print("vs", base, " ".join(f"{n} {gm[base]/gm[n]:.4f}" for n in gm))


if __name__ == "__main__":
    summarize(Path(sys.argv[1]))
