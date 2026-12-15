"""Recompute paired medians from all saved processes. Times in microseconds."""
import csv
import json
import math
from pathlib import Path
from statistics import median
import sys


def read(folder, seeds=(319, 442, 589, 631, 787)):
    records = {}
    for path in sorted((folder / "raw").glob("*.json")):
        name, seed = path.stem.rsplit("-", 1)
        records.setdefault(name, {})[int(seed)] = json.loads(path.read_text())
    for group in records.values():
        assert sorted(group) == list(seeds)
    return {key: list(group.values()) for key, group in records.items()}


def write(path, rows):
    if rows:
        keys = list(dict.fromkeys(key for record in rows for key in record))
        with path.open("w", newline="", encoding="utf-8") as output:
            writer = csv.DictWriter(output, fieldnames=keys)
            writer.writeheader()
            for record in rows:
                writer.writerow({key: round(value, 5) if isinstance(value, float) else value
                                 for key, value in record.items()})


def measure(group, key, warm):
    return [median(item["methods"][key]["ns"][warm:]) / 1000 for item in group]


def wins(base, choice):
    return sum(first > second for first, second in zip(base, choice))


def counters(samples):
    result = {}
    for event in samples[0]:
        values = []
        for sample in samples:
            status, count, enabled, running = sample[event]
            if status == 0 and enabled == running and running > 0:
                values.append(count / 5)
        if len(values) == len(samples):
            result[event] = median(values)
    if result.get("cycles"):
        result["ipc_estimate"] = result["instructions"] / result["cycles"]
    return result


def main(root, dest, machine):
    stress = root / ("stress" + machine)
    cases = [json.loads(line) for line in (stress / "stress.jsonl").read_text().splitlines()]
    assert [item["seed"] for item in cases] == list(range(2000, 2128))
    stability = []
    for key in cases[0]["methods"]:
        trials = [case["methods"][key] for case in cases]
        tests = [test for item in trials for test in (item, item.get("post", item))]
        passed = sum(item["valid"] and item.get("post", item)["valid"] for item in trials)
        stability.append(dict(method=key, passed=passed, total=len(trials),
                              worst64=repr(max(test["errors"][0] for test in tests if test["errors"][0] is not None)),
                              worst32=repr(max(test["errors"][1] for test in tests if test["errors"][1] is not None)),
                              nonfinite=sum(test["errors"][0] is None for test in trials)))
    write(dest / f"{machine}-stress.csv", stability)
    pairs = []
    for name, group in read(stress, (887, 991, 1013, 1213, 1231)).items():
        assert all(item["valid"] for item in group)
        auto, manual = ([median(item["ns"][key])/item["repeats"]/1000 for item in group]
                        for key in ("automatic", "manual"))
        pairs.append(dict(graph=name, auto_us=median(auto), manual_us=median(manual),
                          gain=median(manual)/median(auto), wins=wins(manual, auto)))
    write(dest / f"{machine}-batch.csv", pairs)
    primary = read(root / ("forms" + machine))
    controls = read(root / ("ctrl" + machine))
    summary, detail = [], []
    for name, group in primary.items():
        first = group[0]
        auto = first["auto"]
        assert all(item["auto"] == auto for item in group)
        times = {}
        candidates, original = [], []
        for key, method in first["methods"].items():
            records = [item["methods"][key] for item in group]
            valid = all(record["valid"] and record["post"]["valid"] and record["repeat_equal"]
                        for record in records)
            record = dict(graph=name, method=key, valid=valid)
            if valid:
                times[key] = record["us"] = median(measure(group, key, 2))
                for index, field in enumerate(("error64_scaled1e9", "error32_scaled1e9")):
                    record[field] = 1.e9 * max(test["errors"][index] for entry in records
                                               for test in (entry, entry["post"]))
                if "plan" in method:
                    candidates.append(key)
                    if not method["plan"]["prepare"]:
                        original.append(key)
            record["setup_us"] = median(median(entry["setup_ns"]) for entry in records) / 1000
            record["first_setup_us"] = median(entry["setup_ns"][0] for entry in records) / 1000
            if "plan" in method:
                record.update({field: value for field, value in method["plan"].items()
                               if field not in ("name", "prepare", "execute")})
                record["bind_us"] = median(entry["bind_ns"] for entry in records) / 1000
            if "counters" in method:
                record.update(counters([entry["counters"] for entry in records]))
            detail.append(record)
        best = min(candidates, key=times.get)
        base = min(original, key=times.get)
        selected = next(row for row in detail if row["graph"] == name and row["method"] == auto)
        planning = median(item["plan_ns"] for item in group) / 1000
        setup = selected["setup_us"]
        saving = times[base] - times[auto]
        row = dict(graph=name, candidates=len(candidates), base=base, base_us=times[base], best=best,
                   best_us=times[best], auto=auto, auto_us=times[auto], gain=times[base]/times[auto],
                   wins=wins(measure(group, base, 2), measure(group, auto, 2)),
                   regret_pct=100 * (times[auto]/times[best] - 1), single=first["single"],
                   search_us=planning, bind_us=selected["bind_us"], setup_us=setup,
                   first_setup_us=selected["first_setup_us"],
                   crossover=math.ceil((planning + selected["bind_us"] + selected["first_setup_us"]) / saving)
                   if saving > 0 else None, eager_us=times["eager"], hand_torch_us=times["hand"])
        if name in controls:
            other = controls[name]
            assert all(item["choice"] == auto and item["methods"]["manual"]["identical"] for item in other)
            for key in ("automatic", "manual", "inductor"):
                passing = all(item["methods"].get(key, {}).get("valid") for item in other)
                if passing:
                    row["paired_" + key + "_us"] = median(measure(other, key, 3))
            if "paired_inductor_us" in row:
                row["first_inductor_us"] = other[0]["first_ns"] / 1000
                row["inductor_gain"] = row["paired_inductor_us"] / row["paired_automatic_us"]
                row["inductor_wins"] = wins(measure(other,"inductor",3), measure(other,"automatic",3))
            row["manual_gain"] = row["paired_manual_us"] / row["paired_automatic_us"]
        summary.append(row)
    write(dest / f"{machine}-summary.csv", summary)
    write(dest / f"{machine}-detail.csv", detail)


if __name__ == "__main__":
    source, destination = map(Path, sys.argv[1:3])
    destination.mkdir(parents=True, exist_ok=False)
    for machine in sys.argv[3:] or ("M4", "Linux"):
        main(source, destination, machine)
