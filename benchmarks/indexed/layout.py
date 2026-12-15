"""Revalidate the full-table candidate against original contiguous Linear weights."""
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from bench import error, plan, Native, reference, CAL


def original(data):
    return [(w.T.contiguous(),b.contiguous()) for w,b in zip(data["w"].chunk(3,1),data["b"].chunk(3))]


def forward(d,weights,ids):
    positions = torch.arange(ids.numel()).unsqueeze(0)
    types = torch.zeros_like(positions)
    x = F.embedding(ids.long().unsqueeze(0),d["word"]) + F.embedding(types,d["seg"])
    x += F.embedding(positions,d["pos"])
    h = F.layer_norm(x,(x.size(-1),),d["gamma"],d["beta"],d["eps"])
    if "a" in d:
        h = F.linear(h,d["a"].T.contiguous(),d["offset"])
    return h[0],torch.cat([F.linear(h,w,b) for w,b in weights],dim=-1)[0]


@torch.inference_mode()
def run(tag):
    x = torch.load(tag+".pt",weights_only=True)
    w = original(x)
    suffix = torch.jit.load(tag+".jit").eval()
    corpus = json.loads(Path(tag+".ids.json").read_text())
    corpus.update(json.loads(Path(tag+".fresh.json").read_text()))
    p = plan("full",x,None)
    for n in (32,64,128,256,512):
        op = Native(x,n,p)
        checks = []
        for seed in [CAL,2027,2029,2039,2053,2063]:
            ids = torch.tensor(corpus[f"{seed}_{n}"],dtype=torch.int32)
            if len(ids)==8 and seed==CAL:
                continue
            assert ids.min()>=0 and ids.max()<len(x["word"]) and ids.shape[1]==n
            step = len(ids)//8
            for i in range(0,len(ids),step):
                row = ids[i]
                op.run(row)
                h,q = op.out
                f,g = forward(x,w,row)
                a,b = reference(x,row)
                y = suffix(f,g)
                gap = max(error(f,a),error(g,b))
                end = error(y,suffix(a,b)) if gap else 0.
                checks.append(dict(seed=seed,request=i,layout_prefix=gap,layout_end=end,
                                   prefix=max(error(f,h),error(g,q)),encoder=error(y,suffix(h,q))))
        Path("raw",f"{tag}_{n}.json").write_text(json.dumps(checks))
        print(tag,n,max(r["layout_end"] for r in checks),max(r["encoder"] for r in checks),flush=True)


if __name__=="__main__":
    for tag in ("tiny","mini","albert"):
        run(tag)
