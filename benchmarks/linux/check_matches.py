"""Validate every match reported by audit.py in an existing unified run."""
import copy
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import torch
from bench import lib, validate
from folda.demand import compile_demands

repo, catalog, audit, seed = sys.argv[1:]
seed = int(seed)
rows = json.loads(Path(catalog).read_text())["levels"]["2"]
with open(audit) as f:
    entries = list(csv.DictReader(f))
assert [int(r["id"]) for r in entries] == list(range(1, 101))
with torch.inference_mode():
    for r in entries:
        if r["status"] != "matched":
            continue
        i = int(r["id"])
        path = Path(repo)/"KernelBench"/"level2"/r["file"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == rows[i-1]["sha256"]
        spec = importlib.util.spec_from_file_location("task", path)
        task = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(task)
        torch.manual_seed(seed+1000*i)
        model = task.Model(*task.get_init_inputs()).eval()
        x, = task.get_inputs()
        compiled = compile_demands(torch.fx.symbolic_trace(model), lib)
        y = compiled(x)
        result = validate(y, copy.deepcopy(model).double()(x.double()), model(x))
        print(json.dumps(dict(seed=seed, id=i, **result)), flush=True)
