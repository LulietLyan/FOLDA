"""One automatic rewrite, two storage formats, one or two consumers, and task 51."""
import copy
import json
import os
from pathlib import Path
import random
import sys

import torch
from torch import nn, fx
from bench import lib, task, timed, validate
from folda.demand import compile_demands
import relax51
import scorch


class Branches(nn.Module):
    def __init__(self, two, sparse):
        super().__init__()
        self.two = two
        self.fc = nn.Linear(2048, 2048, bias=False)
        if sparse:
            w = self.fc.weight * (torch.rand_like(self.fc.weight) < 0.01)
            self.fc.weight = nn.Parameter(w.to_sparse_csr(), requires_grad=False)
        self.s = nn.Parameter(torch.rand(2048))
        self.b = nn.Parameter(torch.randn(2048)*0.01)

    def forward(self, x):
        y = self.fc(x)
        if not self.two:
            return torch.mean(y, dim=1)
        z = y*self.s + self.b
        a = torch.mean(z+y, dim=1)
        b = torch.sum(z-y, dim=-1)/2048
        return torch.sigmoid(a) + b


class ScorchProjection(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.weight = weight

    def forward(self, x):
        y = scorch.matmul(self.weight, x.T.contiguous())
        return (y if isinstance(y, torch.Tensor) else y.to_torch()).T


def exercise(label, model, x, rng):
    def compile_graph():
        return compile_demands(fx.symbolic_trace(model), lib)

    rewritten, build = timed(compile_graph)
    assert rewritten is not None
    stats = rewritten.folda_statistics
    record = dict(case=label, build_prepare_ns=build, graph=str(rewritten.graph),
                  statistics=stats.packed.size(0), errors={}, first_ns={}, rounds=[])
    funcs = dict(original=lambda: model(x), demand=lambda: rewritten(x))
    reference = model(x)
    if label == "kb51":
        truth = copy.deepcopy(model).double()(x.double())
        for name, p in (("relax", None), ("relax_dot", stats.packed[0])):
            funcs[name], record[name+"_compile_ns"] = timed(
                lambda: relax51.build(x, model, p, name+"-51"))
    else:
        oracle = Branches(model.two, False).eval()
        oracle.fc.weight.copy_(model.fc.weight.to_dense())
        oracle.s.copy_(model.s)
        oracle.b.copy_(model.b)
        truth = oracle.double()(x.double())
        if model.fc.weight.layout == torch.sparse_csr:
            external = copy.copy(model)
            external._modules = model._modules.copy()
            external.fc = ScorchProjection(model.fc.weight)
            funcs["scorch_matmul"] = lambda: external(x)
    order = list(funcs)
    rng.shuffle(order)
    for name in order:
        y, record["first_ns"][name] = timed(funcs[name])
        record["errors"][name] = validate(y, truth, reference)
        del y
    del truth, reference
    for _ in range(18):
        rng.shuffle(order)
        record["rounds"].append({name: timed(funcs[name])[1] for name in order})
    return record


@torch.inference_mode()
def run(seed):
    scorch.set_num_threads(torch.get_num_threads())
    relax51.register(lib)
    rng = random.Random(seed)
    cases = ["dense1", "dense2", "csr1", "csr2", "kb51"]
    rng.shuffle(cases)
    record = dict(seed=seed, pid=os.getpid(), torch=torch.__version__,
                  threads=torch.get_num_threads(), tvm=relax51.tvm.__version__,
                  cpu=os.environ["TVM_CPU"], tests=[])
    for label in cases:
        if label == "kb51":
            torch.manual_seed(seed+51000)
            model = task.Model(*task.get_init_inputs()).eval()
            x, = task.get_inputs()
        else:
            torch.manual_seed(seed)
            model = Branches(label.endswith("2"), label.startswith("csr")).eval()
            x = torch.rand(256, 2048)
        t = exercise(label, model, x, rng)
        record["tests"].append(t)
        print(label, t["errors"], flush=True)
        Path(f"run-{seed}.json").write_text(json.dumps(record, indent=2)+"\n")
        del x, model


if __name__ == "__main__":
    run(int(sys.argv[1]))
