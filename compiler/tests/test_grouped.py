import unittest

try:
    import torch
    from folda.grouped import GroupedAttention
except ImportError:
    torch = None


def head_loop(query, key, value, mask, heads, kv_heads, dim, scale):
    pieces = []
    groups = heads // kv_heads
    for head in range(heads):
        kv = head // groups
        q = query[:, head * dim:(head + 1) * dim]
        k = key[:, kv * dim:(kv + 1) * dim]
        v = value[:, kv * dim:(kv + 1) * dim]
        score = torch.matmul(q, k.transpose(0, 1)) * scale + mask
        prob = torch.softmax(score.float(), dim=-1).type_as(score)
        pieces.append(torch.matmul(prob, v))
    return torch.cat(pieces, dim=1)


@unittest.skipIf(torch is None, "requires torch")
class GroupedReference(unittest.TestCase):
    def test_matches_head_loop(self):
        torch.manual_seed(19)
        heads, kv_heads, dim, tokens = 8, 2, 16, 12
        module = GroupedAttention(heads, kv_heads, dim).eval().half()
        query = torch.randn(tokens, heads * dim, dtype=torch.float16)
        key = torch.randn(tokens, kv_heads * dim, dtype=torch.float16)
        value = torch.randn(tokens, kv_heads * dim, dtype=torch.float16)
        mask = torch.zeros(tokens, tokens, dtype=torch.float16)
        mask = mask.masked_fill(torch.triu(torch.ones(tokens, tokens, dtype=torch.bool), 1),
                                torch.finfo(torch.float16).min)
        got = module(query, key, value, mask)
        ref = head_loop(query, key, value, mask, heads, kv_heads, dim, module.scale)
        torch.testing.assert_close(got, ref, rtol=0, atol=0)
