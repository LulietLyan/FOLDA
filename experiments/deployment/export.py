"""Export public timings from a completed, audited deployment snapshot."""
import json
from pathlib import Path
import shutil
import sys


def subset(row, keys):
    return {key: row[key] for key in keys.split()}


def kernelbench(root):
    for section in ("main", "conv"):
        for path in sorted((root / "rerun" / "level2" / section / "raw").glob("2-*.json")):
            row = json.loads(path.read_text())
            data = subset(row, "level id family seed pid status")
            if "graph" in row:
                data["graph"] = True  # The summary only checks whether FX tracing succeeded.
            if section == "conv":
                data.update(subset(row, "first_ns torch_ns"))
            else:
                data.update(subset(row, "backend first error rounds"))
                data["region"] = subset(row["region"], "reduction terms")
                data["build"] = {k: subset(v, "full prepare_ns compile_ns")
                                 for k, v in row["build"].items()}
            yield data


def benchmark(formal):
    for path in sorted((formal / "bench").glob("*.jsonl")):
        run, threads, phase = path.stem.split("-")
        for line in path.read_text().splitlines():
            row = subset(json.loads(line), "n_gpu_layers gpu_info devices no_kv_offload no_op_offload "
                         "flash_attn type_k type_v model_size model_n_params n_threads n_batch n_ubatch "
                         "n_prompt n_depth n_gen samples_ns")
            if row["n_threads"] != int(threads):
                raise ValueError(path)
            yield dict(run=int(run), phase=phase, **row)


def requests(formal):
    for line in (formal / "server" / "requests.jsonl").read_text().splitlines():
        raw = json.loads(line)
        row = subset(raw, "n request ttft_ns end_ns evaluated predicted truncated generated")
        row["timings"] = subset(raw["timings"], "prompt_n cache_n predicted_n prompt_ms")
        # Preserve event timing and count without publishing the actual generated tokens.
        row["events"] = [[stamp, len(ids)] for stamp, ids in raw["events"]]
        yield row


def save(path, rows):
    with path.open("x", encoding="utf-8", newline="\n") as out:
        for row in rows:
            print(json.dumps(row, separators=(",", ":")), file=out)


def export(root, dest):
    formal = root / "formal"
    dest.mkdir(parents=True, exist_ok=False)
    kb = dest / "kernelbench"
    qwen = dest / "qwen"
    kb.mkdir()
    qwen.mkdir()
    save(kb / "seeds.jsonl", kernelbench(root))
    save(qwen / "samples.jsonl", benchmark(formal))
    save(qwen / "requests.jsonl", requests(formal))
    shutil.copyfile(root / "platforms.pdf", dest / "platforms.pdf")
    for name in ("level2.csv", "level2-groups.csv", "level2-failures.csv", "native-controls.csv",
                 "kernelbench-source.json"):
        shutil.copyfile(root / name, kb / name)
    for name in ("benchmark.csv", "latency.csv", "profile.csv", "layers.csv", "validation.csv",
                 "process.csv"):
        shutil.copyfile(formal / name, qwen / name)
    for name in ("4-128.csv", "4-512.csv"):
        shutil.copyfile(formal / "profile" / name, qwen / ("profile-" + name))


if __name__ == "__main__":
    source, destination = sys.argv[1:]
    export(Path(source), Path(destination))
