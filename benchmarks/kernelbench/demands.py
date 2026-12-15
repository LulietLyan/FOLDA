"""Audit the pinned suite separately from legacy partial generation."""
import csv
import json
from pathlib import Path
import sys

import torch
from bench import load
from trace_cpu import trace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/"compiler"))
from folda.demand import analyze, compile_demands
from folda.demand_groups import ReadoutSearch


def catalog():
    manifest = json.loads((ROOT/"results/kernelbench/kernelbench-source.json").read_text())
    data = json.loads(Path(__file__).with_name("catalog.json").read_text())
    assert data["revision"] == manifest["revision"] == "423217d9fda91e0c2d67e4a43bf62f96f6d104f1"
    rows = data["levels"]["2"]
    assert len(rows) == manifest["levels"]["2"] == 100
    assert sorted(r["id"] for r in rows) == list(range(1, 101))
    return rows


def audit(row, tasks):
    model, inputs = load(row, 127, tasks)
    record = dict(id=row["id"], sha256=row["sha256"], family=row["family"], trace=0,
                  linear=0, matched=0, readers=0, eligible=0, rank="", shared=0,
                  executed=0, passed=0, fallback=1, reason="")
    try:
        graph = trace(model)
    except Exception as error:
        record["reason"] = "trace_" + type(error).__name__
        return record
    record["trace"] = 1
    roots = [n for n in graph.graph.nodes if n.op == "call_module"
             and type(graph.get_submodule(n.target)) is torch.nn.Linear
             and len(n.args) == 1 and not n.kwargs
             and getattr(n.args[0], "op", None) == "placeholder"]
    record["linear"] = len(roots)
    counts = []
    for node in roots:
        layer = graph.get_submodule(node.target)
        plan = analyze(graph, node, layer.out_features)
        if plan:
            counts.append(len(plan[1]))
    lowered = compile_demands(graph)
    record["reason"] = "unsupported_use" if roots else "no_direct_linear"
    if lowered is None:
        assert not counts
        return record
    search = ReadoutSearch(lowered.folda_statistics, vector_plans=True)
    assert counts == [search.count]
    record.update(matched=1, readers=search.count, rank=search.space.width)
    if search.count == 1:
        record["reason"] = "single_reduction"
    else:
        record["eligible"] = 1
        if "basis" in search.options(search.full):
            raise RuntimeError(f"shared candidate in {row['id']}: full timing and validation required")
        record["reason"] = "independent_rows"
    return record


if __name__ == "__main__":
    assert __debug__
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    print(torch.__version__)
    with torch.inference_mode():
        rows = [audit(r, Path(sys.argv[1])) for r in catalog()]
    with Path(sys.argv[2]).open("x", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    for key in ("trace", "linear", "matched", "eligible", "shared", "executed", "passed", "fallback"):
        print(key, sum(r[key] for r in rows))
    print("matches", [(r["id"], r["readers"]) for r in rows if r["matched"]])
