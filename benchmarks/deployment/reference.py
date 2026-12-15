"""Independent dense Qwen3-4B or 8B forward. Recompute history in the requested dtype."""
import json
import time
from pathlib import Path

from safetensors.torch import load_file
import torch
from torch.nn.functional import linear,silu


def reference(weights,ids,dtype):
    n = len(ids)
    h = weights["model.embed_tokens.weight"][ids].to(dtype)
    freq = 1000000.**(-torch.arange(0,128,2,dtype=dtype)/128)
    theta = torch.outer(torch.arange(n,dtype=dtype),freq).repeat(1,2)
    c,s = theta.cos(),theta.sin()

    def rope(x):
        left,right = x.chunk(2,dim=-1)
        return x*c+torch.cat((-right,left),dim=-1)*s

    def norm(x,name):
        return (x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1.e-6))*weights[name+".weight"].to(dtype)

    def mm(x,name):
        return linear(x,weights[name+".weight"].to(dtype))

    # Four query heads read each key/value head.
    mask = torch.full((n,n),-torch.inf,dtype=dtype).triu(1)
    for index in range(36):
        block = f"model.layers.{index}."
        a = block+"self_attn."
        f = block+"mlp."
        x = norm(h,block+"input_layernorm")
        query = rope(norm(mm(x,a+"q_proj").view(n,32,128).transpose(0,1),a+"q_norm"))
        key = rope(norm(mm(x,a+"k_proj").view(n,8,128).transpose(0,1),a+"k_norm"))
        value = mm(x,a+"v_proj").view(n,8,128).transpose(0,1)
        heads = []
        for g in range(8):
            q = query[g*4:g*4+4]
            score = (q @ key[g].T)/(128.**.5)
            prob = torch.softmax(score+mask,-1)
            heads.append(prob @ value[g])
        merged = torch.cat(heads).transpose(0,1).reshape(n,4096)
        h = h+mm(merged,a+"o_proj")
        x = norm(h,block+"post_attention_layernorm")
        h = h+mm(silu(mm(x,f+"gate_proj"))*mm(x,f+"up_proj"),f+"down_proj")
    # 4B ties embeddings, 8B has a separate output head. Split over output rows.
    last = norm(h[[-9,-1]],"model.norm")
    head = weights.get("lm_head.weight", weights["model.embed_tokens.weight"])
    return torch.cat([linear(last,w.to(dtype)) for w in head.split(4096)],-1)


@torch.inference_mode()
def main():
    root = Path(".")
    dest = root/"references"
    dest.mkdir(exist_ok=True)
    weights = {}
    for shard in sorted(Path("qwen").glob("*.safetensors")):
        weights.update(load_file(str(shard)))
    assert all(x.dtype==torch.bfloat16 for x in weights.values()) and len(weights)==398
    assert set(weights)==set(json.loads(Path("qwen/model.safetensors.index.json").read_text())["weight_map"])
    torch.set_num_threads(4)
    for n in (128,512):
        ids = torch.tensor([int(x) for x in (root/f"{n}.ids").read_text().split()])
        assert len(ids)==n+8
        for bits,dtype in [(32,torch.float32),(64,torch.float64)]:
            start = time.monotonic()
            values = reference(weights,ids,dtype)
            assert values.shape==(2,151936) and torch.isfinite(values).all()
            values.numpy().tofile(str(dest/f"{n}-{bits}.bin"))
            print(n,bits,torch.__version__,time.monotonic()-start,values.argmax(-1).tolist(),flush=True)


if __name__=="__main__":
    main()
