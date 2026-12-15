"""Unmodified Hugging Face Qwen3 FP32, same token stream and cache boundary.

Use file-backed parameters verified by weights.py. Loading the tied output
matrix twice is unnecessary on the 24 GiB machine.
"""
import json
from pathlib import Path
import time
import torch
from transformers import AutoConfig,Qwen3ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

from weights import gguf


@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    cfg=AutoConfig.from_pretrained("qwen",local_files_only=True)
    cfg.dtype=torch.float32
    cfg._attn_implementation="eager"
    with torch.device("meta"):
        model=Qwen3ForCausalLM(cfg)
    reader=gguf.GGUFReader("qwen3-4b-f32.gguf",mode="c")
    table={t.name:t.data for t in reader.tensors}
    entries=json.loads(Path("weights.json").read_text())
    state={e["original"]:torch.from_numpy(table[e["gguf"]]) for e in entries}
    assert cfg.tie_word_embeddings and len(state)==398
    state["lm_head.weight"]=state["model.embed_tokens.weight"]
    model.load_state_dict(state,strict=True,assign=True)
    model.model.rotary_emb=Qwen3RotaryEmbedding(cfg,device="cpu")
    model.tie_weights()
    model.eval()
    assert all(p.device.type=="cpu" and p.dtype==torch.float32 for p in model.parameters())
    assert all(x.device.type=="cpu" for x in model.buffers())
    for n in (128,512):
        ids=torch.tensor([int(x) for x in Path(f"{n}.ids").read_text().split()])[None,:]
        assert ids.shape==(1,n+8)
        t0=time.monotonic()
        result=model(input_ids=ids[:,:n],use_cache=True,logits_to_keep=1)
        samples=[result.logits[0,-1].clone()]
        for pos in range(n,n+8):
            result=model(input_ids=ids[:,pos:pos+1],past_key_values=result.past_key_values,
                         use_cache=True,logits_to_keep=1)
        scores=torch.stack([*samples,result.logits[0,-1]])
        assert scores.dtype==torch.float32 and scores.shape==(2,151936) and torch.isfinite(scores).all()
        scores.numpy().tofile(f"references/{n}-upstream.bin")
        print(n,time.monotonic()-t0,scores.argmax(-1).tolist(),flush=True)


if __name__=="__main__":
    main()
