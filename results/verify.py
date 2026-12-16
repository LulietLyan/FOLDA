"""Recompute public benchmark tables from numeric samples without model dependencies."""
import csv
import json
import math
from pathlib import Path
import shutil
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
BENCH = ROOT.parent / "benchmarks"
KERNELBENCH = ROOT / "kernelbench"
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
    rows = deployment.rows(KERNELBENCH / "seeds.jsonl")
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
    compare(results, KERNELBENCH / "level2.csv")
    for source, name in (("controls", "native-controls"), ("failures", "level2-failures"),
                         ("groups", "level2-groups")):
        compare(table(work / f"{source}.csv"), KERNELBENCH / f"{name}.csv")
    group = table(work / "groups.csv")[0]
    print("Level 2: {faster}/{total} faster, {strict} valid, {failed} failed, "
          "{replayed} replays".format(**group))
    print(f"Valid median {float(group['p50']):.3f}x, geometric mean {float(group['gmean_valid']):.3f}x")


def qwen(work):
    formal = ROOT / "qwen"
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
        (work / name).mkdir(parents=True)
    shutil.copyfile(formal / "requests.jsonl", work / "server/requests.jsonl")
    for n in deployment.LENGTHS:
        name = f"4-{n}.csv"
        shutil.copyfile(formal / ("profile-" + name), work / "profile" / name)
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


def scale():
    """Public structural evidence only. Recomputing minors requires the pinned weights."""
    folder = ROOT / "demand_space"
    manifest = json.loads((folder/"qwen8.json").read_text())
    def digest(s):
        return len(s)==64 and set(s)<=set("abcdef0123456789")
    check(manifest["files"].keys()==manifest["sizes"].keys() and
          all(digest(s) for s in manifest["files"].values()) and digest(manifest["gguf_sha256"]), "8B pins")
    check(sum(k.endswith(".safetensors") for k in manifest["files"])==5, "8B shard count")
    shapes = {"attn_k+attn_v":2048,"attn_q":4096,"ffn_gate":12288,"ffn_up":12288}
    minors = table(folder/"weights8.csv")
    check([(int(r["layer"]),r["rows"]) for r in minors]==
          [(i,k) for i in (0,17,35) for k in shapes], "8B minor coverage")
    for r in minors:
        rows = shapes[r["rows"]]
        check((int(r["outputs"]),r["inputs"],int(r["minor"]),r["prime"])==
              (rows,"4096",min(rows,4096),"65521"), "8B rank")
        check(digest(r["minor_sha256"]) and digest(r["inverse_sha256"]), "8B evidence")
    attention = table(folder/"attention8.csv")
    check([int(r["tokens"]) for r in attention]==[128,512],"8B attention samples")
    for r in attention:
        n = int(r["tokens"])
        check([int(r[k]) for k in ("group","width","prime","coordinates","distinct_sums","last_rank")]==
              [0,128,65521,6,n*(n-1)//2,min(n-1,128)], "8B key differences")
        check(r["first_full_prefix"]==("129" if n>=129 else "") and
              digest(r["k_sha256"]) and digest(r["v_sha256"]), "8B full prefix")


def check_service_inputs():
    def prompts(path):
        return {(r["length"],r["mode"],r["request"]):r["prompt_sha256"]
                for r in table(path/"stage-requests.csv")}
    path = ROOT/"pipeline"
    original = prompts(path)
    check(len(original)==30 and original==prompts(path/"qwen8"), "different 4B/8B prompt IDs")
    check(len(set(original.values()))==10,"expected ten distinct prompts")


def forms(platform):
    folder = ROOT / "forms"
    detail = table(folder / f"{platform}-detail.csv")
    summary = table(folder / f"{platform}-summary.csv")
    paired = table(folder / f"{platform}-batch.csv")
    check({r["graph"] for r in paired} == {r["graph"] for r in summary}, "paired coverage")
    for row in paired:
        ratio = float(row["manual_us"]) / float(row["auto_us"])
        check(math.isclose(ratio, float(row["gain"]), abs_tol=1e-5), "same-form gain")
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
        if graph == "norm":
            print(f"{platform} normalized projection over original: {ratio:.3f}x")


if __name__ == "__main__":
    scale()
    for platform in ("M4", "Linux"):
        forms(platform)
    subprocess.run([sys.executable, "-B", str(BENCH/"paper"/"report.py"),
                    str(ROOT.parent/"paper"/"data")], check=True)
    subprocess.run([sys.executable, "-B", str(BENCH/"pipeline"/"report.py"),
                    str(ROOT/"pipeline")], check=True)
    for script in ("paper/supplement.py","pipeline/stage_report.py","demand_space/tile_report.py",
                   "demand_space/fixed_report.py","demand_space/joint_report.py","native/verify.py",
                   "native/head_report.py","native/graph_report.py",
                   "native/phase_report.py","native/phase_selection_report.py","native/range_report.py",
                   "native/transfer_report.py"):
        subprocess.run([sys.executable, "-B", str(BENCH/script)], check=True)
    subprocess.run([sys.executable, "-B", str(BENCH/"pipeline"/"stage_report.py"), "--8b"], check=True)
    check_service_inputs()
    for folder in ("demand_space/m4", "demand_space/arm"):
        subprocess.run([sys.executable, "-B", str(BENCH/"demand_space"/"report.py"),
                        str(ROOT/folder)], check=True)
    subprocess.run([sys.executable, "-B", str(BENCH/"demand_space"/"compare.py"),
                    str(ROOT/"demand_space")], check=True)
    with TemporaryDirectory() as tmp:
        kernelbench(Path(tmp) / "level2")
        qwen(Path(tmp) / "qwen")
    print("Public timing tables verified. Logit errors checked from archived maxima only.")
