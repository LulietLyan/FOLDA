"""Qwen3 decoder-layer graph used by FOLDA inference experiments."""
from __future__ import annotations

import torch
from torch import nn

from folda.grouped import GroupedAttention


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
