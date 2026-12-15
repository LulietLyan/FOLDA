"""Aggregate all cases, including rejections. No valid-only timing averages."""
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys


SEEDS = {
    "shear": [2513, 2557, 2591, 2657, 2693],
    "shearRange": [2801, 2861, 2909, 2957, 3011],
    "shearNew": [3511, 3533, 3571, 3613, 3631, 3671, 3691, 3727, 3761, 3793, 3821],
    "shearFactor": [4039, 4073, 4091, 4133, 4177, 4201, 4253, 4283, 4327, 4357, 4391],
    "shearVerify": list(range(5003, 5020)),
    "shearProbe": list(range(6101, 6120)),
}


def data(root, batch):
    folder = root / batch
    for line in (folder / "records.sha256").read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        assert sha256((folder / name).read_bytes()).hexdigest() == digest
    cases = defaultdict(list)
    for path in sorted((folder / "raw").glob("*.json")):
        case, seed = path.stem.rsplit("-", 1)
        record = json.loads(path.read_text())
        assert record["seed"] == int(seed)
        cases[case].append(record)
    assert len(cases) == dict(shear=10, shearRange=24, shearNew=6, shearFactor=6, shearVerify=9, shearProbe=11)[batch]
    for group in cases.values():
        assert sorted(item["seed"] for item in group) == SEEDS[batch]
    if batch == "shear":
        group = [json.loads(line) for line in (folder / "replay.jsonl").read_text().splitlines()]
        assert [item["seed"] for item in group] == list(range(2000, 2128))
        cases["replay"] = group
    return cases


def latency(item, key):
    return median(item["methods"][key]["ns"][3:]) / item["requests"] / 1000


def summarize(batch, name, group):
    timings, rows = {}, []
    for key in sorted(group[0]["methods"]):
        measurements = [item["methods"][key] for item in group]
        passed = sum(row["valid"] for row in measurements)
        for row in measurements:
            assert row["valid"] == (None not in row["errors"] and max(row["errors"]) < 1.e-4)
            assert row.get("repeat_equal", True)
        proofs = [row["bound"] for row in measurements if "bound" in row]
        bounded = [bound["error"] for bound in proofs if bound["error"] is not None]
        for row in measurements:
            if row.get("bound", {}).get("accepted"):
                assert row["errors"][0] is not None and row["errors"][0] <= row["bound"]["error"] + 1.e-11
        if passed == len(group) and name != "replay":
            timings[key] = median(latency(item, key) for item in group)
        valid64 = [row["errors"][0] for row in measurements if row["errors"][0] is not None]
        valid32 = [row["errors"][1] for row in measurements if row["errors"][1] is not None]
        rows.append(dict(batch=batch, case=name, method=key, total=len(group), passed=passed,
                         nonfinite=len(group)-len(valid64), worst64=max(valid64, default=None),
                         worst32=max(valid32, default=None), checked=len(proofs),
                         bound_pass=sum(proof["accepted"] for proof in proofs),
                         worst_bound=max(bounded, default=None), pairs=median(row["pairs"] for row in measurements),
                         us=timings.get(key), setup_us=median(row["setup_ns"] for row in measurements)/1000,
                         bind_us=median(row["bind_ns"] for row in measurements)/1000))
    choices = [item["policies"].get("probe", item["policies"]["separate"]) if "policies" in item else
               item["selected"] if "selected" in item else item["choice"] for item in group]
    passed = sum(1 for key, item in zip(choices, group) if key and item["methods"][key]["valid"])
    chosen = None
    best = min(timings, key=timings.get) if timings else None
    if name != "replay" and passed == len(group):
        chosen = median(latency(item, key) for key, item in zip(choices, group))
    selection_cost = median(item.get("decision_ns", item.get("search_ns")) for item in group)/1000
    if best:
        oracle = median(min(latency(item, key) for key, rec in item["methods"].items() if rec["valid"])
                        for item in group)
    else:
        oracle = None
    summary = dict(batch=batch, case=name, total=len(group), gap_max=max(item["reference_gap"] for item in group),
                   gaps_at_least_1e_minus4=sum(item["reference_gap"] >= 1.e-4 for item in group),
                   incompatible=sum(item["reference_gap"] >= 2.e-4 for item in group),
                   chosen=" ".join(f"{key or 'none'}={count}" for key, count in Counter(choices).items()),
                   choice_pass=passed, abstain=choices.count(None), choice_us=chosen, decision_us=selection_cost,
                   best_fixed=best, best_fixed_us=timings.get(best), oracle_us=oracle,
                   gap_pct=100*(chosen/oracle-1) if chosen and oracle else None, **timings)
    return summary, rows


def policies(batch, name, group):
    for policy in group[0]["policies"]:
        chosen = [item["policies"][policy] for item in group]
        abstain = chosen.count(None)
        passed = sum(key is not None and item["methods"][key]["valid"] for key, item in zip(chosen, group))
        valid = passed == len(group)
        time = median(latency(item, key) for item, key in zip(group, chosen)) if valid else None
        oracle = median(min(latency(item, key) for key, row in item["methods"].items() if row["valid"])
                        for item in group) if valid else None
        yield dict(batch=batch, case=name, policy=policy, total=len(group), pass_count=passed,
                   wrong=len(group)-passed-abstain, abstain=abstain, us=time,
                   gap_pct=100*(time/oracle-1) if valid else None,
                   probe_us=median(item["probe_result"]["extra_ns"] for item in group)/1000
                   if policy.startswith("probe") else None,
                   plan_counts=" ".join(f"{key or 'none'}={count}" for key, count in Counter(chosen).items()))


def write(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(root):
    summary, detail, choices = [], [], []
    for batch in SEEDS:
        for name, group in data(root, batch).items():
            row, records = summarize(batch, name, group)
            summary.append(row)
            detail.extend(records)
            if batch in ("shearVerify", "shearProbe"):
                choices.extend(policies(batch, name, group))
    write(root/"summary.csv", summary)
    write(root/"detail.csv", detail)
    write(root/"policies.csv", choices)
    print(len(summary), "groups,", len(detail), "method rows")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
