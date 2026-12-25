"""Exact screen of aligned 4-output x 64-input tiles in unmodified Qwen3 weights."""
import csv
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import sys

import numpy as np
from weights import gguf_reader, residues

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"experiments/deployment"))
sys.path.insert(0,str(ROOT/"compiler"))
P = 65521
NAMES = dict(attn_q="self_attn.q_proj",attn_k="self_attn.k_proj",attn_v="self_attn.v_proj",
             ffn_gate="mlp.gate_proj",ffn_up="mlp.up_proj")


def det4(values):
    """Laplace expansion along the first two rows. Reduce both factors before multiplication."""
    a,b,c,d = residues(values,P).astype(np.int64).transpose(1,2,0)
    det = 0
    for i,j in combinations(range(4),2):
        k,l = sorted({0,1,2,3}-{i,j})
        ab = (a[i]*b[j]-a[j]*b[i]) % P
        cd = (c[k]*d[l]-c[l]*d[k]) % P
        det += (-1)**(i+j+1)*ab*cd
    return det % P


def screen(bits):
    m,k = bits.shape
    if m%4 or k%64 or bits.dtype!=np.uint16 or np.any((bits & 0x7f80)==0x7f80):
        raise ValueError("requires aligned, finite BF16 weights")
    tiles = bits.reshape(m//4,4,k//64,64).transpose(0,2,1,3)
    ok = det4(tiles[:,:,:,:4].reshape(-1,4,4)).reshape(m//4,k//64)!=0
    rest = tiles[~ok]
    first = int(ok.sum())
    for h in range(4,64,4):
        if not len(rest):
            break
        rest = rest[det4(rest[:,:,h:h+4])==0]
    histogram = [0]*5
    if len(rest):
        from folda.demand_space import factor
        for block in rest:
            matrix = (block.astype("<u4")<<16).view("<f4")
            histogram[factor(matrix.tolist()).width]+=1
    return [ok.size,first,ok.size-first-len(rest),*histogram]


def main(model, base, out):
    if model=="4B":
        read = gguf_reader(base)
    elif model=="8B":
        from scale import shards
        data = shards(base)
        def read(layer,name):
            return data[f"model.layers.{layer}.{NAMES[name]}.weight"]
    else:
        raise ValueError(model)
    writer = csv.writer(out,lineterminator="\n")
    writer.writerow("layer projection m k bf16_sha256 tiles first later exact0 exact1 exact2 exact3 exact4".split())
    for layer in range(36):
        for name in NAMES:
            bits = read(layer,name)
            writer.writerow([layer,name,*bits.shape,sha256(bits).hexdigest(),*screen(bits)])
        out.flush()


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("source hash checks require assertions")
    with Path(sys.argv[3]).open("x",newline="") as f:
        main(sys.argv[1],Path(sys.argv[2]),f)
