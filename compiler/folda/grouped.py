"""Grouped-query attention recognized and lowered by the graph compiler."""
import ctypes as ct

import torch
from torch import fx, nn

from .native_linear import _check


class _LeafAttention(fx.Tracer):
    def is_leaf_module(self, module, module_qualified_name):
        return type(module) is GroupedAttention or super().is_leaf_module(
            module, module_qualified_name)


def trace_graph(module):
    """Trace a graph while keeping grouped attention as one compiler-visible operator."""
    tracer = _LeafAttention()
    graph = tracer.trace(module)
    return fx.GraphModule(tracer.root, graph).eval()


class GroupedAttention(nn.Module):
    """Reference GQA used while tracing. Lowering replaces it with the native operator."""

    def __init__(self, heads, kv_heads, head_dim):
        super().__init__()
        if (type(heads) is not int or type(kv_heads) is not int or type(head_dim) is not int
                or min(heads, kv_heads, head_dim) <= 0 or heads % kv_heads):
            raise ValueError("invalid grouped attention shape")
        self.heads = heads
        self.kv_heads = kv_heads
        self.head_dim = head_dim
        self.groups = heads // kv_heads
        self.scale = head_dim ** -0.5

    def forward(self, query, key, value, mask):
        pieces = []
        width = self.head_dim
        for head in range(self.heads):
            kv = head // self.groups
            q = query[:, head * width:(head + 1) * width]
            k = key[:, kv * width:(kv + 1) * width]
            v = value[:, kv * width:(kv + 1) * width]
            score = torch.matmul(q, k.transpose(0, 1)) * self.scale
            score = score + mask
            prob = torch.softmax(score.float(), dim=-1).type_as(score)
            pieces.append(torch.matmul(prob, v))
        return torch.cat(pieces, dim=1)


class NativeGroupedAttention(nn.Module):
    def __init__(self, source, library, workers):
        super().__init__()
        self.heads = source.heads
        self.kv_heads = source.kv_heads
        self.head_dim = source.head_dim
        self.scale = float(source.scale)
        self.workers = workers
        self.lib = library
        self.lib.folda_gqa_f16.argtypes = [ct.c_int] * 5 + [ct.c_void_p] * 5 + [ct.c_float, ct.c_int]
        self.lib.folda_gqa_f16.restype = ct.c_int

    def forward(self, query, key, value, mask):
        tokens, width = query.shape
        kv_tokens = key.shape[0]
        _check(query, (tokens, self.heads * self.head_dim), torch.float16)
        _check(key, (kv_tokens, self.kv_heads * self.head_dim), torch.float16)
        _check(value, (kv_tokens, self.kv_heads * self.head_dim), torch.float16)
        _check(mask, (tokens, kv_tokens), torch.float16)
        out = query.new_empty(query.shape)
        status = self.lib.folda_gqa_f16(
            tokens, kv_tokens, self.heads, self.kv_heads, self.head_dim,
            query.data_ptr(), key.data_ptr(), value.data_ptr(), mask.data_ptr(),
            out.data_ptr(), self.scale, self.workers)
        if status:
            raise RuntimeError("native grouped attention failed", status)
        return out
