"""Validate the saved reference path against the uncut Transformers encoder on the export host."""
import json
import torch
from torch.nn import functional as F
from transformers import BertModel, AlbertModel
from prepare import ROOT, META, OUT


@torch.no_grad()
def validate(tag):
    cls = AlbertModel if tag=="albert" else BertModel
    model = cls.from_pretrained(ROOT/tag,local_files_only=True,attn_implementation="eager",
                                add_pooling_layer=False).eval()
    ids = json.loads((META/(tag+".ids.json")).read_text())
    ids.update(json.loads((META/(tag+".fresh.json")).read_text()))
    inputs = torch.load(OUT/(tag+".pt"),weights_only=True)
    suffix = torch.jit.load(str(OUT/(tag+".jit"))).eval()
    comparisons = {}
    for dtype in (torch.float32,torch.float64):
        d = {k:v.to(dtype) if torch.is_tensor(v) else v for k,v in inputs.items()}
        suffix.to(dtype=dtype)
        model.to(dtype=dtype)
        for key,request in [("2029_32",0),("2027_64",0),("2027_128",3),("2053_256",6),("2039_512",4)]:
            row = torch.tensor(ids[key][request])
            ref = model(row[None,:],return_dict=False)[0]
            x = d["word"][row]+d["seg"][0]+d["pos"][:len(row)]
            h = F.layer_norm(x,(x.shape[-1],),d["gamma"],d["beta"],d["eps"])
            if "a" in d:
                h = F.linear(h,d["a"].T,d["offset"])
            qkv = torch.cat([F.linear(h,w.T,b) for w,b in zip(d["w"].chunk(3,1),d["b"].chunk(3))],1)
            y = suffix(h,qkv)
            delta = float((ref-y).abs().max())
            comparisons[f"{dtype}_{key}_{request}"]=delta
            print(tag,dtype,key,delta,flush=True)
        (META/(tag+".audit.json")).write_text(json.dumps(comparisons,indent=2))


if __name__=="__main__":
    torch.set_num_threads(1)
    for tag in ("tiny","mini","albert"):
        validate(tag)
