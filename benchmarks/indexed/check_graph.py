"""Check that generic FX extraction recovers the benchmark's explicit cut."""
import json
from time import perf_counter_ns

import torch
from torch import nn
from transformers import BertModel, AlbertModel
from folda.indexed import Projection, compose, factor
from folda.indexed_graph import infer
from prepare import ROOT, META, OUT


class Cut(nn.Module):
    """Adapter exposes the four edges of the first attention region."""
    def __init__(self, model):
        super().__init__()
        emb = model.embeddings
        self.first = emb.word_embeddings
        self.second = emb.token_type_embeddings
        self.third = emb.position_embeddings
        self.norm = emb.LayerNorm
        self.map = getattr(model.encoder,"embedding_hidden_mapping_in",None)
        if self.map is None:
            attention = model.encoder.layer[0].attention.self
        else:
            attention = model.encoder.albert_layer_groups[0].albert_layers[0].attention
        self.left,self.middle,self.right = attention.query,attention.key,attention.value

    def forward(self,i,j,k):
        v = self.norm(self.first(i)+self.second(j)+self.third(k))
        if self.map is not None:
            v = self.map(v)
        return v,self.left(v),self.middle(v),self.right(v)


@torch.no_grad()
def check(tag):
    cls = AlbertModel if tag=="albert" else BertModel
    model = cls.from_pretrained(ROOT/tag,local_files_only=True,attn_implementation="eager",
                                add_pooling_layer=False).eval()
    adapter = Cut(model).eval()
    start = perf_counter_ns()
    graph = torch.fx.symbolic_trace(adapter)
    trace_us = (perf_counter_ns()-start)*.001
    start = perf_counter_ns()
    region = infer(graph,frozen=True,reassociate=True)
    infer_us = (perf_counter_ns()-start)*.001
    assert region.preserved==(0,) and region.projected==(1,2,3)
    data = torch.load(OUT/(tag+".pt"),weights_only=True)
    for name,tensor in zip(("word","seg","pos","gamma","beta"),(*region.sources,region.gamma,region.beta)):
        assert torch.equal(data[name],tensor)
    assert region.eps==data["eps"]
    path = [Projection(data["w"],data["b"])]
    if "a" in data:
        path.insert(0,Projection(data["a"],data["offset"]))
    explicit = compose([path])
    wdiff = float((explicit.weight-region.linear.weight).abs().max())
    bdiff = float((explicit.bias-region.linear.bias).abs().max())
    assert max(wdiff,bdiff)<1.e-12
    ids = torch.tensor(json.loads((META/(tag+".fresh.json")).read_text())["2063_256"][0])
    indices = (ids,torch.zeros_like(ids),torch.arange(len(ids)))
    ref = adapter(*indices)
    hidden = model.embeddings(ids.unsqueeze(0))[0]
    if adapter.map is not None:
        hidden = adapter.map(hidden)
    assert torch.equal(hidden,ref[0])
    selected = ids.unique()
    table = factor(region.sources,region.gamma,region.beta,region.linear,selected=selected,
                   frozen=True,reassociate=True)
    raw = sum(t[j].double() for t,j in zip(region.sources,indices))
    scale = torch.rsqrt(raw.var(dim=-1,keepdim=True,unbiased=False)+region.eps)
    actual = table.read(indices,scale)
    err = float((actual-torch.cat(ref[1:],dim=1)).abs().max())
    assert err<1.e-4
    result = dict(trace_us=trace_us,infer_us=infer_us,inputs=region.indices,preserved=region.preserved,
                  projected=region.projected,widths=region.widths,weight_gap=wdiff,bias_gap=bdiff,
                  sample_error=err,graph=graph.code)
    (META/(tag+".graph.json")).write_text(json.dumps(result,indent=2))
    print(tag,trace_us,infer_us,wdiff,bdiff,err)


if __name__=="__main__":
    torch.set_num_threads(3)
    for tag in ("tiny","mini","albert"):
        check(tag)
