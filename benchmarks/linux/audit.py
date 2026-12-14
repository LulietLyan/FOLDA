"""Screen the frozen Level 2 set. Structural matches are not numerical successes."""
import csv
import gc
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import torch
from folda.demand import compile_demands

base = Path(__file__).resolve().parents[1]/"kernelbench"
sys.path.insert(0, str(base))
from trace_cpu import trace


@torch.inference_mode()
def inspect(row, path):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == row["sha256"]
    spec = importlib.util.spec_from_file_location("task", path)
    task = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(task)
    torch.manual_seed(2081 + 1000*row["id"])
    model = task.Model(*task.get_init_inputs()).eval()
    gm = trace(model)
    if not any(type(m) is torch.nn.Linear for m in gm.modules()):
        return "no_linear", ""
    opt = compile_demands(gm)
    if opt is None:
        return "rejected", ""
    return "matched", opt.folda_statistics.packed.size(0)


if __name__ == "__main__":
    torch.set_num_threads(4)
    root = Path(sys.argv[1])/"KernelBench"/"level2"
    cases = json.loads((base/"catalog.json").read_text())["levels"]["2"]
    assert len(cases) == 100
    out = csv.writer(sys.stdout)
    out.writerow(["id", "file", "status", "statistics_or_error"])
    for row in cases:
        try:
            status, reason = inspect(row, root/row["file"])
        except Exception as exc:
            status, reason = "error", repr(exc)[:150]
        out.writerow([row["id"], row["file"], status, reason])
        gc.collect()
