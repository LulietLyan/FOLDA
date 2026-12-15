"""New shapes and 48 unseen passages per block. Paired measurement over contiguous requests."""
import json
import random
from pathlib import Path
import torch
from bench import CAL, plan, Native, verify, measure, reference, error


@torch.inference_mode()
def run(tag):
    x = torch.load(tag+".pt",weights_only=True)
    x64 = {k:t.double() if isinstance(t,torch.Tensor) else t for k,t in x.items()}
    suffix = torch.jit.load(tag+".jit").eval()
    suffix64 = torch.jit.load(tag+".jit").eval().double()
    src = json.loads(Path(tag+".ids.json").read_text())
    train = torch.cat([torch.tensor(rows).flatten() for k,rows in src.items() if k.startswith(str(CAL)+"_")])
    kinds = ["direct"]+(["compose"] if "a" in x else [])+["512","full"]
    static = {kind:plan(kind,x,train) for kind in kinds}
    Path("raw",tag+".json").write_text(json.dumps({k:dict(static=p["static"],setup=p["setup"]) for k,p in static.items()}))
    corpus = json.loads(Path(tag+".fresh.json").read_text())
    for n in (64,256):
        ops = {key:Native(x,n,p) for key,p in static.items()}
        for seed in [2017,2027,2029,2039,2053,2063]:
            ids = torch.tensor(corpus[f"{seed}_{n}"],dtype=torch.int32)
            assert ids.shape==(48,n) and ids.min()>=0 and ids.max()<len(x["word"])
            rng = random.Random(n*10000+seed)
            # Time before validation. A call traverses the entire block once.
            for op in ops.values():
                op.run(torch.tensor(src["2017_512"][0][:n],dtype=torch.int32))
            bench = []
            order = list(ops)
            for i in range(9):
                rng.shuffle(order)
                for name in order:
                    bench.append([i,name,ops[name].run(ids),1])
            hit = float((ops["512"].slots[ids.long()]>=0).float().mean())
            # Check all 48 prefix outputs. End-to-end samples spaced through the block.
            chosen = list(range(0,48,6))
            enc_ids = ids[chosen].contiguous()
            checks = verify(ops,enc_ids,x,x64,suffix,suffix64)
            for row in checks:
                row["request"]=chosen[row["request"]]
            for i in range(48):
                if i in chosen:
                    continue
                refs = [reference(d,ids[i]) for d in (x,x64)]
                for name,op in ops.items():
                    op.run(ids[i])
                    h,q=op.out
                    err = [[error(h,u),error(q,v)] for u,v in refs]
                    checks.append(dict(method=name,request=i,prefix=err))
            end = measure(ops,enc_ids,rng,suffix,16)
            result = dict(tag=tag,n=n,seed=seed,prefix=bench,encoder=end,checks=checks,hit=hit)
            Path("raw",f"{tag}_{seed}_{n}.json").write_text(json.dumps(result))
            print(tag,n,seed,hit,flush=True)


if __name__=="__main__":
    for tag in ("tiny","mini","albert"):
        run(tag)
