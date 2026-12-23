#!/usr/bin/env python3
"""Compile one Qwen3-8B FP16 decoder layer with the FOLDA graph compiler."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch
from torch import fx, nn
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "compiler"))
from folda.arena import Device
from folda.graph_plan import compile_graph
from folda.grouped import GroupedAttention, trace_graph
from folda.price import gemm_model

MODEL = Path("/Users/ai_group/LiangJM_Workspace/models/Qwen3-8B-fp16")
WORKERS = 4


class RMSNorm(nn.Module):
    def __init__(self, weight, eps):
        super().__init__()
        self.weight = nn.Parameter(weight.detach().clone(), requires_grad=False)
        self.eps = float(eps)

    def forward(self, x):
        y = x.float()
        scale = torch.rsqrt(torch.mean(y * y, dim=-1, keepdim=True) + self.eps)
        return (y * scale * self.weight.float()).type_as(x)


class Layer(nn.Module):
    def __init__(self, layer, heads, kv_heads, head_dim, eps):
        super().__init__()
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.groups = heads // kv_heads
        self.scale = head_dim ** -0.5
        self.input_norm = RMSNorm(layer.input_layernorm.weight, eps)
        self.post_norm = RMSNorm(layer.post_attention_layernorm.weight, eps)
        self.q_proj = layer.self_attn.q_proj
        self.k_proj = layer.self_attn.k_proj
        self.v_proj = layer.self_attn.v_proj
        self.o_proj = layer.self_attn.o_proj
        self.q_norm = RMSNorm(layer.self_attn.q_norm.weight, eps)
        self.k_norm = RMSNorm(layer.self_attn.k_norm.weight, eps)
        self.gate = layer.mlp.gate_proj
        self.up = layer.mlp.up_proj
        self.down = layer.mlp.down_proj
        self.act = nn.SiLU()
        self.attn = GroupedAttention(heads, kv_heads, head_dim)

    def norm_heads(self, x, norm, heads):
        y = x.reshape(-1, self.head_dim)
        y = norm(y)
        return y.reshape(-1, heads * self.head_dim)

    def rope(self, x, cos, sin, heads):
        y = x.reshape(-1, heads, self.head_dim)
        half = self.head_dim // 2
        left = y[:, :, :half]
        right = y[:, :, half:]
        rotated = torch.cat((right * -1, left), dim=-1)
        mixed = y * cos.unsqueeze(1) + rotated * sin.unsqueeze(1)
        return mixed.reshape(-1, heads * self.head_dim)

    def attend(self, q, k, v, mask):
        return self.attn(q, k, v, mask)

    def forward(self, x, cos, sin, mask):
        hidden = self.input_norm(x)
        query = self.rope(self.norm_heads(self.q_proj(hidden), self.q_norm, self.heads),
                          cos, sin, self.heads)
        key = self.rope(self.norm_heads(self.k_proj(hidden), self.k_norm, self.kv_heads),
                        cos, sin, self.kv_heads)
        value = self.v_proj(hidden)
        hidden = x + self.o_proj(self.attend(query, key, value, mask))
        residual = hidden
        hidden = self.post_norm(hidden)
        hidden = self.down(self.act(self.gate(hidden)) * self.up(hidden))
        return residual + hidden


def causal_mask(tokens, dtype):
    mask = torch.zeros(tokens, tokens, dtype=dtype)
    mask = mask.masked_fill(torch.triu(torch.ones(tokens, tokens, dtype=torch.bool), 1),
                            torch.finfo(dtype).min)
    return mask


def main():
    lib = Path(sys.argv[1])
    tokens = int(sys.argv[2]) if len(sys.argv) > 2 else 32
    torch.set_num_threads(4)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float16, local_files_only=True, low_cpu_mem_usage=True
    ).eval()
    layer = model.model.layers[0]
    graph_layer = Layer(
        layer,
        model.config.num_attention_heads,
        model.config.num_key_value_heads,
        model.config.head_dim,
        model.config.rms_norm_eps,
    ).eval().half()

    ids = torch.randint(100, 1000, (1, tokens), generator=torch.Generator().manual_seed(7619 + tokens))
    with torch.inference_mode():
        hidden = model.model.embed_tokens(ids)
        position = torch.arange(tokens).unsqueeze(0)
        cos, sin = model.model.rotary_emb(hidden, position)
        causal = torch.full((1, 1, tokens, tokens), torch.finfo(torch.float16).min, dtype=torch.float16)
        causal = torch.triu(causal, diagonal=1)
        reference = layer(
            hidden,
            attention_mask=causal,
            position_ids=position,
            position_embeddings=(cos, sin),
            use_cache=False,
        )
        if isinstance(reference, tuple):
            reference = reference[0]

    x = hidden[0].contiguous()
    cos2 = cos[0].contiguous()
    sin2 = sin[0].contiguous()
    mask = causal_mask(tokens, torch.float16)
    with torch.inference_mode():
        rewritten = graph_layer(x, cos2, sin2, mask)
    delta = (rewritten.float() - reference[0].float()).abs().max().item()
    print("rewrite_max_abs", delta, "finite", bool(torch.isfinite(rewritten).all()), flush=True)

    gm = trace_graph(graph_layer)
    device = Device(lib, workers=WORKERS)
    price = gemm_model(tile=device.tile, workers=device.workers, composed=True)
    start = time.perf_counter()
    program = compile_graph(gm, (x, cos2, sin2, mask), device, price, calls=10000)
    print("compile_s", time.perf_counter() - start, flush=True)
    with torch.inference_mode():
        got = program(x, cos2, sin2, mask)
    print(
        "compiled_vs_rewrite",
        (got.float() - rewritten.float()).abs().max().item(),
        "compiled_vs_hf",
        (got.float() - reference[0].float()).abs().max().item(),
        flush=True,
    )


if __name__ == "__main__":
    main()
