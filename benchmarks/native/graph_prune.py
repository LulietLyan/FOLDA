"""Paired cold-compile check of the split bound, without changing device prices."""
import copy
import hashlib
import json
from pathlib import Path
from random import Random

import numpy as np
import torch
from torch import fx
from graph_trial import CASES,SEEDS,Residual,sample,Device,compile_graph,errors


def compare(case,seed,device,model,calls):
    rng = np.random.Generator(np.random.PCG64(seed))
    gm = fx.symbolic_trace(Residual(case,rng).eval()).eval()
    validation,x = [sample(rng,case[:2],23) for _ in range(2)]
    digest = hashlib.sha256()
    for tensor in (*gm.parameters(),validation,x):
        digest.update(tensor.detach().numpy())
    original = gm(x)
    ref = copy.deepcopy(gm).double()(x.double())
    order = ["predict","bounded"]
    random = Random(seed+calls)
    records = []
    for _ in range(3):
        random.shuffle(order)
        pair = {}
        for method in order:
            prog = compile_graph(gm,validation,device,model,calls=calls,policy=method)
            stats = prog.stats
            step, = stats["attempts"]
            compare_error = errors(prog(x),original,ref)
            pair[method] = dict(total_ns=stats["total_ns"],validation=step["errors"],
                                heldout=compare_error,**{k:step[k] for k in
                                ("enumerate_ns","solve_ns","keys","ns","candidates","proofs")})
            del prog
        for field in ("keys","ns","validation","heldout"):
            assert pair["bounded"][field]==pair["predict"][field]
        records.append(pair)
    return dict(spec=case,seed=seed,calls=calls,digest=digest.hexdigest(),pairs=records)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("requires assertions")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    device = Device("graph/native.so")
    model = json.loads(Path("graph/model.json").read_text())
    with torch.inference_mode(),Path("prune/data.jsonl").open("x") as out:
        for case in CASES:
            for seed in SEEDS:
                for n in (1,10000):
                    row = compare(case,seed,device,model,n)
                    print(json.dumps(row,allow_nan=False,separators=(",",":")),file=out,flush=True)
            print(case)
