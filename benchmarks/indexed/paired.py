"""Same-address comparison and an A/A control. Reuse validated inputs for attribution."""
import itertools
import json
from pathlib import Path
import random
from time import perf_counter_ns

import torch
from bench import plan, Native


@torch.inference_mode()
def paired(tag):
    data = torch.load(tag+".pt",weights_only=True)
    suffix = torch.jit.load(tag+".jit").eval()
    src = json.loads(Path(tag+".ids.json").read_text())
    src.update(json.loads(Path(tag+".fresh.json").read_text()))
    prepared = [plan(kind,data,None) for kind in ("direct","full")]
    for n in [32,64,128,256,512]:
        a,b = (Native(data,n,p) for p in prepared)
        assert "a" not in data
        for index in (13,14,15):
            b.ptr[index]=a.ptr[index]
        b.out=a.out
        ops = (a,a,b)
        for seed in [2027,2029,2039,2053,2063]:
            ids = torch.tensor(src[f"{seed}_{n}"],dtype=torch.int32)
            if len(ids)>8:
                ids = ids[::6].contiguous()
            assert ids.shape==(8,n) and ids.min()>=0 and ids.max()<len(data["word"])
            for op in ops:
                op.run(ids[0])
                suffix(*op.out)
            records=[]
            generator = random.Random(7*seed+n)
            for i,row in enumerate(ids):
                orders = list(itertools.permutations(range(3)))
                generator.shuffle(orders)
                for j,order in enumerate(orders):
                    for index in order:
                        op = ops[index]
                        t0=perf_counter_ns()
                        op.run(row)
                        t1=perf_counter_ns()
                        suffix(*op.out)
                        t2=perf_counter_ns()
                        records.append([i,j,index,(t1-t0)*.001,(t2-t1)*.001])
            Path("raw",f"{tag}_{seed}_{n}.json").write_text(json.dumps(records))
            print(tag,n,seed,flush=True)


if __name__=="__main__":
    for tag in ("tiny","mini"):
        paired(tag)
