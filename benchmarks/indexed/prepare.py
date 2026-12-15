"""Extract real inference prefixes and trace the untouched encoder suffix."""
import json
from pathlib import Path

import pyarrow.parquet as pq
import torch
from transformers import BertModel, BertTokenizerFast, AlbertModel, AlbertTokenizerFast
import transformers

from folda.conditioning import match

ROOT = Path("output/trained")
OUT = ROOT / "export"
META = Path("experiments/indexed/inputs")
SEEDS = [2017, 2027, 2029, 2039, 2053, 2063]
LENGTHS = [32, 128, 512]


def survey(model):
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        b = module.weight.T.contiguous()
        paired = match(b)
        u = torch.nn.functional.normalize(b.double(), dim=1)
        cos = (u @ u.T).abs().fill_diagonal_(0)
        yield dict(layer=name, shape=list(b.shape), paired=len(paired), zeros=int((u.norm(dim=1)==0).sum()),
                   max_cos=float(cos.max()), above_09=int((cos.max(dim=1).values >= .9).sum()))


class Suffix(torch.nn.Module):
    def __init__(self, layers, shared, depth, heads, hidden):
        super().__init__()
        self.layers = layers
        self.shared, self.depth, self.heads, self.hidden = shared, depth, heads, hidden

    def forward(self, h, qkv):
        # Eager, unmasked, batch size 1. Match the original head layout.
        d = self.hidden // self.heads
        x = h.unsqueeze(0)
        q, k, v = (t.reshape(1, -1, self.heads, d).transpose(1, 2)
                   for t in qkv.chunk(3, dim=-1))
        p = torch.softmax((q @ k.transpose(-1, -2)) / (d ** .5), dim=-1)
        y = (p @ v).transpose(1, 2).contiguous().reshape(1, -1, self.hidden)
        first = self.layers[0]
        if self.shared:
            a = first.attention
            y = a.LayerNorm(x + a.dense(y))
            y = first.full_layer_layer_norm(first.ff_chunk(y) + y)
        else:
            y = first.feed_forward_chunk(first.attention.output(y, x))
        for index in range(1, self.depth):
            y = self.layers[0 if self.shared else index](y)[0]
        return y


def streams(tokenizer, corpus):
    tokenizer.backend_tokenizer.no_padding()
    tokenizer.backend_tokenizer.no_truncation()
    parts = tokenizer.backend_tokenizer.encode_batch(corpus, add_special_tokens=False)
    ids = torch.tensor([token for part in parts for token in part.ids])
    assert not bool((ids == tokenizer.pad_token_id).any())
    # Disjoint token intervals, fixed calibration block, no test frequencies in preparation.
    cuts = ids.chunk(len(SEEDS))
    result = {}
    for block, seed in zip(cuts, SEEDS):
        g = torch.Generator().manual_seed(seed)
        for n in LENGTHS:
            rows = block[:8*(n-2)].reshape(8, n-2)
            block = block[8*(n-2):]
            result[f"{seed}_{n}"] = [[tokenizer.cls_token_id] + row.tolist() + [tokenizer.sep_token_id]
                                    for row in rows[torch.randperm(8, generator=g)]]
    return result


@torch.no_grad()
def prepare(tag, corpus):
    shared = tag == "albert"
    folder = ROOT / tag
    cls, tok = (AlbertModel, AlbertTokenizerFast) if shared else (BertModel, BertTokenizerFast)
    model, info = cls.from_pretrained(folder, local_files_only=True, attn_implementation="eager",
                                     add_pooling_layer=False, output_loading_info=True)
    assert not info["missing_keys"] and not info["mismatched_keys"]
    model.eval()
    cfg = model.config
    assert cfg.position_embedding_type == "absolute"
    tokenizer = tok.from_pretrained(folder, local_files_only=True)
    requests = streams(tokenizer, corpus)
    (META / (tag+".ids.json")).write_text(json.dumps(requests))
    e = model.embeddings
    enc = model.encoder
    if shared:
        assert cfg.num_hidden_groups == cfg.inner_group_num == 1
        layers = enc.albert_layer_groups[0].albert_layers
        a = layers[0].attention
    else:
        layers = enc.layer
        a = layers[0].attention.self
    readers = (a.query, a.key, a.value)
    data = dict(word=e.word_embeddings.weight, pos=e.position_embeddings.weight,
                seg=e.token_type_embeddings.weight, gamma=e.LayerNorm.weight, beta=e.LayerNorm.bias,
                w=torch.cat([r.weight.T for r in readers], dim=1), b=torch.cat([r.bias for r in readers]))
    if shared:
        m = enc.embedding_hidden_mapping_in
        data.update(a=m.weight.T.contiguous(), offset=m.bias)
    torch.save({**{k:v.detach().contiguous() for k,v in data.items()}, "eps":e.LayerNorm.eps}, OUT / (tag+".pt"))
    suffix = Suffix(layers, shared, cfg.num_hidden_layers, cfg.num_attention_heads, cfg.hidden_size).eval()
    checks = {}
    for n in LENGTHS:
        ids = torch.tensor([requests[f"{SEEDS[-1]}_{n}"][0]])
        h = e(ids)
        if shared:
            h = m(h)
        qkv = torch.cat([r(h) for r in readers], -1)
        if not checks:
            trace = torch.jit.trace(suffix, (h[0], qkv[0]))
            trace.save(str(OUT / (tag+".jit")))
        original = model(ids, return_dict=False)[0]
        actual = trace(h[0], qkv[0])
        checks[n] = float((original - actual).abs().max())
        assert torch.equal(original, actual), checks
    rows = list(survey(model))
    record = dict(survey=rows, suffix_check=checks, unused=info["unexpected_keys"],
                  shapes={k:list(v.shape) for k,v in data.items()}, seeds=SEEDS, lengths=LENGTHS,
                  torch=torch.__version__, transformers=transformers.__version__, eps=e.LayerNorm.eps,
                  sources=json.loads((folder/"sources.json").read_text())+json.loads((ROOT/"wiki/sources.json").read_text()))
    (META / (tag+".json")).write_text(json.dumps(record, indent=2))
    print(tag, checks, len(rows), sum(x["paired"] for x in rows), max(x["max_cos"] for x in rows), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(3)
    OUT.mkdir(exist_ok=True)
    META.mkdir(exist_ok=True, parents=True)
    texts = pq.read_table(next((ROOT/"wiki").glob("*.parquet")))["text"].to_pylist()
    for name in ("tiny", "mini", "albert"):
        prepare(name, [t for t in texts if t.strip()])
