"""Recompute public benchmark tables from numeric samples without model dependencies."""
import csv
import json
import math
from pathlib import Path
import shutil
from statistics import geometric_mean, median
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
BENCH = ROOT.parent / "benchmarks"
DATA = ROOT / "deployment"
sys.path.insert(0, str(BENCH / "deployment"))
import summarize as deployment


def check(condition, message):
    if not condition:
        raise ValueError(message)


def table(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def compare(rows, published):
    expected = table(published)
    check(len(rows) == len(expected), f"row count in {published.name}")
    for i, (row, saved) in enumerate(zip(rows, expected), 1):
        for key, value in row.items():
            if str(value) != saved[key]:
                label = f"{published.name} row {i}, {key}: {value} != {saved[key]}"
                try:
                    check(math.isclose(float(value), float(saved[key]), rel_tol=1e-12), label)
                except ValueError:
                    raise ValueError(label) from None


def kernelbench(work):
    rows = deployment.rows(DATA / "seeds.jsonl")
    check(len(rows) == 237, "Level 2 seed coverage")
    for section in ("conv", "main"):
        (work / section / "raw").mkdir(parents=True)
    for row in rows:
        section = "conv" if row["family"].startswith("Conv") else "main"
        name = f"2-{int(row['id']):03}-{int(row['seed'])}.json"
        with (work / section / "raw" / name).open("x") as f:
            json.dump(row, f)
    subprocess.run([sys.executable, "-B", str(BENCH / "kernelbench" / "summarize.py"), str(work)],
                   stdout=subprocess.DEVNULL, check=True)
    results = table(work / "summary.csv")
    for row in results:
        row["validated_ratio"] = row["ratio"] if row["status"] == "ok" else ""
    compare(results, DATA / "level2.csv")
    for source, name in (("controls", "native-controls"), ("failures", "level2-failures"),
                         ("groups", "level2-groups")):
        compare(table(work / f"{source}.csv"), DATA / f"{name}.csv")
    group = table(work / "groups.csv")[0]
    print("Level 2: {faster}/{total} faster, {strict} valid, {failed} failed, "
          "{replayed} replays".format(**group))
    print(f"Valid median {float(group['p50']):.3f}x, geometric mean {float(group['gmean_valid']):.3f}x")


def qwen(work):
    formal = DATA / "formal"
    samples = {}
    for row in deployment.rows(formal / "samples.jsonl"):
        phase, threads = row["phase"], row["n_threads"]
        n, times = deployment.bench_row(row, phase, threads, 16, 3)
        key = phase, threads, n, row["run"]
        check(key not in samples, f"duplicate benchmark record {key}")
        samples[key] = times
    check(len(samples) == 16, "llama-bench coverage")
    output = []
    for threads in (1, 4):
        for phase in ("pp", "tg"):
            for n in deployment.LENGTHS:
                a, b = (samples[phase, threads, n, run] for run in (1, 2))
                ms = median([median(a), median(b)])
                output.append(dict(phase=phase, threads=threads, n=n, ms_per_token=ms,
                                   tokens_per_second=1000 / ms, first_ms=median(a), second_ms=median(b),
                                   min_ms=min(a + b), max_ms=max(a + b)))
                print(f"{phase}{n} {threads} thread(s): {1000/ms:.2f} tokens/s")
    compare(output, formal / "benchmark.csv")
    for name in ("server", "profile"):
        shutil.copytree(formal / name, work / name)
    # The server reducer only uses whether an event carries any tokens.
    for row in deployment.server(work):
        print(f"{row['n']} tokens: first {row['first_ms']/1000:.3f}s, total {row['request_ms']/1000:.3f}s")
    deployment.profile(work)
    for name in ("latency.csv", "profile.csv", "layers.csv"):
        compare(table(work / name), formal / name)
    validation = table(formal / "validation.csv")
    check([(int(r["n"]), int(r["step"])) for r in validation] ==
          [(n, i) for n in deployment.LENGTHS for i in (0, 8)], "checkpoint coverage")
    for r in validation:
        check(r["strict"] == "True" and all(0 <= float(r[k]) < deployment.TOL for k in ("abs32", "abs64")),
              f"checkpoint failed: {r['n']}/{r['step']}")


def peers():
    valid = []
    rows = table(ROOT / "peers" / "inductor.csv")
    check(len({r["id"] for r in rows}) == len(rows) == 9, "paired task coverage")
    for row in rows:
        for name in ("folda", "inductor"):
            times = [float(t) for t in row[name + "_process_ms"].split("|")]
            check(len(times) == 3 and median(times) == float(row[name + "_ms"]), name)
            error = max(float(row[name + "_abs" + bits]) for bits in ("32", "64"))
            check((error < 1e-4) == (row[name + "_ok"] == "True"), name + " accuracy")
        if row["folda_ok"] == row["inductor_ok"] == "True":
            ratio = float(row["inductor_ms"]) / float(row["folda_ms"])
            check(math.isclose(ratio, float(row["speedup"])), "peer speedup")
            valid.append((row["backend"], ratio))
        else:
            check(not row["speedup"], "failed task counted as a speedup")
    direct = geometric_mean(ratio for method, ratio in valid if method == "accelerate")
    print(f"TorchInductor: {len(valid)}/9 valid, median {median(r for _, r in valid):.3f}x, "
          f"ordinary projections {direct:.3f}x geometric mean")


def forms(platform):
    folder = ROOT / "forms"
    detail = table(folder / f"{platform}-detail.csv")
    summary = table(folder / f"{platform}-summary.csv")
    for row in summary:
        graph = row["graph"]
        # Handwritten and eager controls have no generated plan or block size.
        plans = [r for r in detail if r["graph"] == graph and r["valid"] == "True" and r["block"]]
        times = {r["method"]: float(r["us"]) for r in plans}
        check(len(times) == int(row["candidates"]), f"{platform} {graph} candidate coverage")
        for key in ("base", "auto", "best"):
            check(times[row[key]] == float(row[key + "_us"]), f"{graph} {key}")
        check(times[row["best"]] == min(times.values()), f"{graph} best")
        original = [times[r["method"]] for r in plans if int(r["setup_macs"]) == 0]
        check(times[row["base"]] == min(original), f"{graph} original")
        ratio = times[row["base"]] / times[row["auto"]]
        check(math.isclose(ratio, float(row["gain"]), abs_tol=0.00001), f"{graph} gain")
        print(f"{platform} {graph}: {ratio:.3f}x")


if __name__ == "__main__":
    subprocess.run([sys.executable, "-B", str(BENCH/"paper"/"report.py"),
                    str(ROOT/"paper")], check=True)
    for folder in ("demand_space", "demand_space/vectors", "demand_space/shenchao/base",
                   "demand_space/shenchao/vectors", "demand_space/shenchao/wheel",
                   "demand_space/shenchao/explicit"):
        subprocess.run([sys.executable, "-B", str(BENCH/"demand_space"/"report.py"),
                        str(ROOT/folder)], check=True)
    subprocess.run([sys.executable, "-B", str(BENCH/"demand_space"/"compare.py"),
                    str(ROOT/"demand_space")], check=True)
    with TemporaryDirectory() as tmp:
        kernelbench(Path(tmp) / "level2")
        qwen(Path(tmp) / "qwen")
    peers()
    for machine in ("M4", "Linux"):
        forms(machine)
    print("Public timing tables verified. Logit errors checked from archived maxima only.")
