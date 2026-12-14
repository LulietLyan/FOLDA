import copy
import random
import torch
from bench import reference, timed, now
from folda.consumer import discover
from folda.torch_cpu import compile_region
from native import build


def truth64(model, inputs, region):
    # Bounded conversion for the 4 GiB linear weights. Each output dot is complete.
    xs = [x.double() for x in inputs]
    if region.weight.numel() < 2**28:
        return copy.deepcopy(model).double()(*xs)
    member = region.start.target
    fc = getattr(model,member)
    class Strips(torch.nn.Module):
        def forward(self,x):
            return torch.cat([torch.nn.functional.linear(x,fc.weight[i:i+1024].double(),
                              fc.bias[i:i+1024].double() if fc.bias is not None else None)
                              for i in range(0,fc.out_features,1024)],1)
    clone = copy.copy(model)
    clone._modules = model._modules.copy()
    setattr(clone,member,Strips())
    return copy.deepcopy(clone).double()(*xs)


def error(y, truth, ref):
    if y.shape!=truth.shape or y.shape!=ref.shape or y.dtype!=torch.float32:
        raise ValueError("shape or dtype mismatch")
    e64,e32 = 0.,0.
    for a,b,c in zip(*(t.reshape(-1).split(1048576) for t in (y,truth,ref))):
        if not (torch.isfinite(a).all() and torch.isfinite(b).all() and torch.isfinite(c).all()):
            raise ValueError("nonfinite result")
        e64 = max(e64,(a.double()-b).abs().max().item())
        e32 = max(e32,(a-c).abs().max().item())
    return dict(abs64=e64,abs32=e32,strict=max(e64,e32)<1e-4)


def attribution(record, inputs, model, region):
    x = inputs[0]
    fc = model.get_submodule(region.start.target)
    truth = torch.nn.functional.linear(x.double(),fc.weight.double(),fc.bias.double())
    y = fc(x)
    acc = y.double().sum(1)
    s = y.sum(1).double()
    pred = truth.sum(1)
    # The old kernel accumulates the unbiassed GEMM, then adds bias separately.
    old = x@fc.weight.T + fc.bias
    d = old.double().sum(1)
    def worst(t):
        return t.abs().max().item()
    record["decomposition"] = dict(projection=worst(y.double()-truth),
        projected_sum=worst(acc-pred), sum_only=worst(s-acc), total=worst(s-pred),
        rounding_only=worst(pred.float().double()-pred), separate_sum=worst(d-pred),
        separate_reduce=worst(old.sum(1).double()-d), separate_total=worst(old.sum(1).double()-pred))


def evaluate(record,model,inputs,graph):
    r = discover(graph) if graph is not None else None
    if r is None:
        record["phase"]="reference"
        return reference(record,model,inputs)
    record["region"] = r.describe()
    record["shape"] = [inputs[0].size(0),*reversed(r.weight.shape)]
    # Freeze the library backend for the public candidate. Use a separately
    # reported all-native control on graphs entirely covered by the epilogue.
    direct = len(r.end.users)==1 and next(iter(r.end.users)).op=="output"
    if not r.reduction and r.bias is None and not r.terms:
        record["phase"]="reference"
        return reference(record,model,inputs)
    variants = ["contract"] if r.reduction else ["accelerate"]
    if direct and not r.reduction:
        variants.append("sme")
    record["route"]="partial"
    record["backend"]=variants[0]
    funcs = {"torch":lambda:model(*inputs)}
    record["build"]={}
    for name in variants:
        start=now()
        changed,kernel,tag=compile_region(graph,r,build,name)
        build_ns=now()-start
        _,prep=timed(kernel.prepare)
        record["build"][name]=dict(tag=tag,compile_ns=build_ns,prepare_ns=prep,
                                   graph=str(changed.graph),full=direct and name!="accelerate")
        funcs[name]=lambda net=changed:net(*inputs)
    record["phase"]="forward"
    rng=random.Random(record["seed"]+1000*record["id"])
    names=list(funcs)
    rng.shuffle(names)
    results={}
    record["first"]={}
    for name in names:
        results[name],record["first"][name]=timed(funcs[name])
    record["output"]=list(results["torch"].shape)
    record["phase"]="validation"
    truth=truth64(model,inputs,r)
    record["error"]={name:error(y,truth,results["torch"]) for name,y in results.items()}
    del results,truth
    if r.reduction=="sum" and r.bias is not None and not r.terms:
        attribution(record,inputs,model,r)
    record["phase"]="timing"
    record["rounds"]=[]
    for _ in range(8):
        rng.shuffle(names)
        record["rounds"].append({name:timed(funcs[name])[1] for name in names})
    record["status"]="ok" if record["error"][variants[0]]["strict"] else "numerical_error"
