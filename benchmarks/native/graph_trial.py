"""End-to-end DAG trials, independent of the calibration and validation inputs."""
import copy
import hashlib
import json
from pathlib import Path
from random import Random
import sys
from time import perf_counter_ns as now

import numpy as np
import torch
from torch import nn,fx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"compiler"))
from folda.arena import Device
from folda.graph_plan import compile_graph,errors,CompileError
from folda.graph_cost import solve,Shape,options

# M, K, number of heads, D, ranks in the two successive regions.
CASES = [
    (80,640,4,12,2,2),
    (193,1025,6,11,3,2),
    (256,2048,6,16,2,3),
    (384,3072,4,32,2,2),
    (144,1536,4,24,4,4),
]
SEEDS = (34031,34057,34061)
POLICIES = ("independent","rank","whole","predict","once","cap")


def sample(rng,dims,bits):
    return torch.from_numpy(rng.integers(-2**bits,2**bits,dims,dtype=np.int32).astype("f")
                            *np.float32(2.**-bits))


def branches(rng,k,d,q,rank):
    rows = sample(rng,(rank,d,k),5)/64
    result = nn.ModuleList()
    for i in range(q):
        op = nn.Linear(k,d)
        if i<rank:
            w = rows[i]
        else:
            a,b = (i-rank)%rank,(i-rank+1)%rank
            w = rows[a]+rows[b]*(1 if i-rank<rank else -1)
            if i-rank>=rank:
                w = w+rows[a]
        op.weight.copy_(w)
        op.bias.copy_(sample(rng,(d,),8)/32)
        result.append(op)
    return result


class Residual(nn.Module):
    def __init__(self,spec,rng):
        super().__init__()
        _,k,q,d,r,s = spec
        self.a = branches(rng,k,d,q,r)
        self.b = branches(rng,q*d,d,q,s)
        self.act = nn.SiLU()

    def forward(self,x):
        first = [op(x) for op in self.a]
        y = self.act(torch.cat(first,1))
        last = [torch.tanh(op(y))+skip for op,skip in zip(self.b,first)]
        return torch.cat(last,1),torch.mean(y,1)


def boundary(stats,model):
    """Find minimum feasible bytes with no timing observations."""
    records = stats["attempts"][0]["specs"]
    table = []
    for i in range(len(stats["ranks"])):
        relevant = [(prefix,mask,Shape(*s)) for prefix,mask,s in records if prefix.startswith(str(i)+"-")]
        choices = [c for prefix,mask,s in relevant for c in options(prefix,mask,s,model)]
        table.append((max(s.q for _,_,s in relevant),choices))
    lo,hi = -1,stats["managed_bytes"]-stats["activation"]
    while lo+1<hi:
        mid = (lo+hi)//2
        if solve(table,1,mid) is None:
            lo = mid
        else:
            hi = mid
    return stats["activation"]+hi


def trial(spec,seed,device,model):
    m,k,*_ = spec
    rng = np.random.Generator(np.random.PCG64(seed))
    gm = fx.symbolic_trace(Residual(spec,rng).eval()).eval()
    validation,x = [sample(rng,(m,k),23) for _ in range(2)]
    digest = hashlib.sha256()
    for tensor in (*gm.parameters(),validation,x):
        digest.update(tensor.detach().numpy())
    original = gm(x)
    reference = copy.deepcopy(gm).double()(x.double())
    programs = {}
    order = list(POLICIES[:-1])
    random = Random(seed)
    random.shuffle(order)
    for name in order:
        programs[name] = compile_graph(gm,validation,device,model,calls=1 if name=="once" else 10000,
                                       policy="predict" if name=="once" else name)
    limit = boundary(programs["predict"].stats,model)
    programs["cap"] = compile_graph(gm,validation,device,model,calls=10000,budget_bytes=limit)
    try:
        compile_graph(gm,validation,device,model,calls=10000,budget_bytes=limit-1)
    except CompileError as exc:
        assert "keys" not in exc.stats["attempts"][0]
    else:
        raise AssertionError("accepted infeasible budget")
    assert programs["cap"].stats["managed_bytes"]==limit
    def check():
        return {key:errors(program(x),original,reference) for key,program in programs.items()}
    pre = check()
    times = {key:[] for key in programs}
    order = list(POLICIES)
    for _ in range(30):
        random.shuffle(order)
        for key in order:
            program = programs[key]
            start = now()
            output = program(x)
            times[key].append(now()-start)
            del output
    post = check()
    return dict(spec=spec,seed=seed,digest=digest.hexdigest(),infeasible=limit-1,
                pre=pre,post=post,forward=times,stats={k:v.stats for k,v in programs.items()})


class Cancellation(nn.Module):
    def __init__(self):
        super().__init__()
        self.ops = nn.ModuleList([nn.Linear(64,16,bias=False) for _ in range(3)])
        for op in self.ops:
            op.weight.zero_()
        self.ops[0].weight[:,0] = self.ops[1].weight[:,0] = 1
        self.ops[0].weight[:,1] = 2.**-24
        self.ops[2].weight[:,1] = 2.**-12

    def forward(self,x):
        return tuple(op(x) for op in self.ops)


def cancellation(device,model):
    x = torch.ones(64,64)
    gm = fx.symbolic_trace(Cancellation().eval()).eval()
    p = compile_graph(gm,x,device,model,calls=10000,policy="rank")
    first,retry = p.stats["attempts"]
    assert max(first["errors"])>=1.e-4 and max(retry["errors"])<1.e-4
    assert retry["method"]=="independent"
    return p.stats


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("requires assertions")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(34001)
    print("torch",torch.__version__,"numpy",np.__version__)
    device = Device("graph/native.so")
    model = json.loads(Path("graph/model.json").read_text())
    with torch.inference_mode():
        stress = cancellation(device,model)
        Path("trial/stress.json").write_text(json.dumps(stress,allow_nan=False))
        with Path("trial/data.jsonl").open("x") as out:
            for case in CASES:
                for seed in SEEDS:
                    row = trial(case,seed,device,model)
                    print(json.dumps(row,separators=(",",":"),allow_nan=False),file=out,flush=True)
                    print(case,seed,row["stats"]["predict"]["attempts"][-1]["keys"])
