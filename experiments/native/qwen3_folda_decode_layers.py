"""Qwen3 FP16 layers that expose KV cache for compiled prefill and decode."""
from __future__ import annotations

import torch

from qwen3_layers import Layer


class PrefillCacheLayer(Layer):
    """Prefill layer that also returns the key and value written into the cache."""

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
        return residual + hidden, key, value


class DecodeLayer(Layer):
    """One-token decode. The slot row writes the new key and value into a fixed cache."""

    def forward(self, x, cos, sin, key_cache, value_cache, mask, slot):
        hidden = self.input_norm(x)
        query = self.rope(self.norm_heads(self.q_proj(hidden), self.q_norm, self.heads),
                          cos, sin, self.heads)
        key = self.rope(self.norm_heads(self.k_proj(hidden), self.k_norm, self.kv_heads),
                        cos, sin, self.kv_heads)
        value = self.v_proj(hidden)
        keep = 1 - slot
        key_cache = key_cache * keep + key * slot
        value_cache = value_cache * keep + value * slot
        hidden = x + self.o_proj(self.attend(query, key_cache, value_cache, mask))
        residual = hidden
        hidden = self.post_norm(hidden)
        hidden = self.down(self.act(self.gate(hidden)) * self.up(hidden))
        return residual + hidden, key_cache, value_cache


class BatchedDecodeLayer(Layer):
    """Decode one new token for every sequence. Attention stays per sequence."""

    def __init__(self, layer, heads, kv_heads, head_dim, eps, batch):
        super().__init__(layer, heads, kv_heads, head_dim, eps)
        if type(batch) is not int or batch < 1:
            raise ValueError("invalid decode batch")
        self.batch = batch

    def forward(self, x, cos, sin, key_cache, value_cache, mask, slot):
        hidden = self.input_norm(x)
        query = self.rope(self.norm_heads(self.q_proj(hidden), self.q_norm, self.heads),
                          cos, sin, self.heads)
        key = self.rope(self.norm_heads(self.k_proj(hidden), self.k_norm, self.kv_heads),
                        cos, sin, self.kv_heads)
        value = self.v_proj(hidden)
        keep = 1 - slot
        key_cache = key_cache * keep + key.unsqueeze(1) * slot
        value_cache = value_cache * keep + value.unsqueeze(1) * slot
        pieces = []
        for index in range(self.batch):
            pieces.append(self.attend(
                query[index:index + 1],
                key_cache[index],
                value_cache[index],
                mask,
            ))
        hidden = x + self.o_proj(torch.cat(pieces, dim=0))
        residual = hidden
        hidden = self.post_norm(hidden)
        hidden = self.down(self.act(self.gate(hidden)) * self.up(hidden))
        return residual + hidden, key_cache, value_cache


def pad_cache(cache, capacity):
    tokens, width = cache.shape
    if tokens > capacity:
        raise ValueError("cache exceeds capacity")
    if tokens == capacity:
        return cache.detach().contiguous()
    padded = cache.new_zeros(capacity, width)
    padded[:tokens] = cache
    return padded.contiguous()


def decode_mask(capacity, filled, dtype):
    mask = torch.zeros(1, capacity, dtype=dtype)
    if filled < capacity:
        mask[:, filled:] = torch.finfo(dtype).min
    return mask


def decode_slot(capacity, position, dtype):
    slot = torch.zeros(capacity, 1, dtype=dtype)
    slot[position] = 1
    return slot


def replicate_cache(cache, batch, capacity):
    padded = pad_cache(cache, capacity)
    return padded.unsqueeze(0).expand(batch, -1, -1).contiguous()
