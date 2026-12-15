"""Pinned Qwen3-8B weight certificates and first-layer inputs, no service claims."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn.functional import linear

from attention import audit
from weights import certificate

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = json.loads((ROOT/"results/demand_space/qwen8.json").read_text())


sys.path.insert(0,str(ROOT/"benchmarks/deployment"))
from scale import shards


def prefix(weights, inputs, dest):
    assert json.loads((inputs/"source.json").read_text())["files"]["tokenizer.json"] == (
        MANIFEST["files"]["tokenizer.json"])
    folder = dest/"inputs"
    folder.mkdir(parents=True)
    def f32(bits):
        return torch.from_numpy((bits.astype("<u4") << 16).view("<f4"))
    def param(key):
        return f32(weights["model.layers.0."+key+".weight"])
    def norm(t, key):
        return (t*torch.rsqrt(t.square().mean(-1,keepdim=True)+1.e-6))*param(key)
    hashes = []
    for n in (128,512):
        ids = list(map(int,(inputs/f"{n}.ids").read_text().split()))[:n]
        assert len(ids) == n
        h = norm(f32(weights["model.embed_tokens.weight"][ids]), "input_layernorm")
        theta = torch.outer(torch.arange(n).float(), 1.e6**(-torch.arange(0,128,2).float()/128))
        theta = theta.repeat(1,2)
        def heads(name, count):
            t = linear(h,param(f"self_attn.{name}_proj")).view(n,count,128)
            if name != "v":
                t = norm(t, f"self_attn.{name}_norm")
                lo, hi = t.chunk(2,dim=-1)
                t = t*theta.cos()[:,None,:]+torch.cat((-hi,lo),-1)*theta.sin()[:,None,:]
            return t[:,:count//8].contiguous().view(-1,128)
        q, k, v = heads("q",32), heads("k",8), heads("v",8)
        score = (q @ k.T) / (128**.5)
        future = torch.arange(n)[None,:] > torch.arange(4*n)[:,None]//4
        y = score.masked_fill(future,-torch.inf).softmax(1) @ v
        for what, t in zip("qkvy", (q,k,v,y)):
            path = f"inputs/{n}-0-{what}.bin"
            raw = t.numpy().tobytes()
            (dest/path).write_bytes(raw)
            hashes.append(hashlib.sha256(raw).hexdigest()+"  "+path)
    (dest/"inputs.sha256").write_bytes(("\n".join(hashes)+"\n").encode())
    with (dest/"attention8.csv").open("x",newline="") as out:
        audit(dest, out)


def certify(weights, dest, layers=(0,17,35)):
    with (dest/"weights8.csv").open("x",newline="") as out:
        writer = csv.writer(out,lineterminator="\n")
        writer.writerow("layer rows outputs inputs minor prime minor_sha256 inverse_sha256".split())
        for layer in layers:
            for tag, group in [("attn_k+attn_v",["self_attn.k","self_attn.v"]),
                               ("attn_q",["self_attn.q"]),("ffn_gate",["mlp.gate"]),
                               ("ffn_up",["mlp.up"])]:
                data = np.concatenate([weights[f"model.layers.{layer}.{k}_proj.weight"] for k in group])
                n = min(data.shape)
                minor = data[:n,:n].copy()
                p, digest = certificate(minor)
                writer.writerow([layer,tag,*data.shape,n,p,hashlib.sha256(minor.tobytes()).hexdigest(),digest])
                out.flush()
                print(layer,tag,n,flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable checks")
    torch.set_num_threads(1)
    base, inputs, dest = map(Path,sys.argv[1:])
    weights = shards(base)
    with torch.inference_mode():
        prefix(weights, inputs, dest)
    certify(weights, dest)
