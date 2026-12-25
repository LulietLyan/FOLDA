"""Execute pinned models. Checkpoint each (level, task, seed) by atomic rename."""
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import time
import traceback
import torch

raw = Path("raw")
now = time.perf_counter_ns


def load(row, seed, tasks=Path("tasks")):
    path = tasks / row["file"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
    spec = importlib.util.spec_from_file_location("task", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    torch.manual_seed(seed + 1000*row["id"])
    model = mod.Model(*mod.get_init_inputs()).eval()
    return model, mod.get_inputs()


def timed(fn):
    start = now()
    result = fn()
    return result, now() - start


def reference(record, model, inputs):
    fn = lambda: model(*inputs)
    a, record["first_ns"] = timed(fn)
    b, record["warm_ns"] = timed(fn)
    record["output"] = list(a.shape)
    assert a.shape == b.shape and a.dtype == b.dtype
    for u,v in zip(a.reshape(-1).split(1048576), b.reshape(-1).split(1048576)):
        if not torch.isfinite(u).all() or not torch.equal(u,v):
            record["status"] = "numerical_error"
            record["reason"] = "Nonfinite or inconsistent PyTorch replay"
            return
    del a,b
    record["torch_ns"] = [timed(fn)[1] for _ in range(2)]
    record["status"] = "replayed"


def run(row, seed, stage, level):
    path = raw/f'{level}-{row["id"]:03}-{seed}.json'
    if path.exists():
        return
    record = dict(id=row["id"], level=level, family=row["family"], seed=seed,
                  pid=os.getpid(), route="fallback", phase="init")
    print(time.strftime("%T"),seed,row["file"],flush=True)
    try:
        model, inputs = load(row, seed)
        record["inputs"] = [list(x.shape) for x in inputs]
        try:
            from trace_cpu import trace
            graph = trace(model)
            record["graph"] = str(graph.graph)
        except Exception as exc:
            graph = None
            record["trace_error"] = repr(exc)
        if stage == "dense":
            record["phase"] = "compile"
            from dense import evaluate
            evaluate(record, model, inputs, graph)
        else:
            record["phase"] = "reference"
            reference(record, model, inputs)
    except Exception as exc:
        record["reason"] = repr(exc)
        if isinstance(exc, MemoryError) or "allocate memory" in str(exc):
            record["status"] = "resource_limit"
        else:
            record["status"] = "compile_failed" if record["phase"]=="compile" else "runtime_failed"
        traceback.print_exc()
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record,indent=2)+"\n")
    tmp.replace(path)
    print(record["status"], record.get("reason",""),flush=True)


def main(stage, level):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    if stage=="matched":
        import matched
        return matched.main(level,int(os.environ["SEED"]))
    if stage=="pool":
        import pool
        return pool.main(level,int(os.environ["SEED"]))
    if stage in ("probe","verify"):
        import probe
        return probe.main(stage)
    rows = json.loads(Path("catalog.json").read_text())["levels"][level]
    if stage in ("conv","dense"):
        assert level=="2"
        rows = [r for r in rows if r["family"].startswith("Conv") == (stage=="conv")]
    for seed in [int(os.environ["SEED"])]:
        order = rows[:]
        random.Random(seed).shuffle(order)
        for row in order:
            run(row, seed, stage, level)
            gc.collect()


if __name__ == "__main__":
    with torch.inference_mode():
        main(*sys.argv[1:])
