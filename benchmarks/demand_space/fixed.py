"""Replay archived FOLDA schedules, then change only the physical execution."""
import copy
import json
from pathlib import Path
from random import Random
from statistics import median
import sys
from time import perf_counter_ns as now

import torch

from tiles import ROOT, fixture, Readers, digest, compile_demands, ReadoutSearch, check
from protocol import READOUTS, SEEDS, WARM, ROUNDS
from folda.readout_fixed import FixedKernels, fixed_graphs, parameters, Groups, price


def replay(name,seed):
    if name in READOUTS:
        kind,m,k,q,_ = READOUTS[name]
        torch.manual_seed(seed)
        model = Readers(kind,k,q).eval()
        pilot,x = torch.randn(2,m,k)
        gm = torch.fx.symbolic_trace(model)
        rows = map(json.loads,(ROOT/"paper/data/main.jsonl").read_text().splitlines())
        source = next(r for r in rows if r["name"]==name and r["seed"]==seed)
        checksum = digest(pilot,x,gm.fc.weight,gm.fc.bias)
        assert source["input"]==checksum
        masks = [digest(getattr(gm,f"v{i}")) for i in range(q)]
        assert source["masks"]==masks
    else:
        gm,pilot,x = fixture(name,seed)
        rows = map(json.loads,(ROOT/"results/kernelbench/derived.jsonl").read_text().splitlines())
        source = next(r for r in rows if r["id"]==int(name[1:]) and r["seed"]==seed)
        checksum,masks = digest(x,*gm.state_dict().values()),[]
        assert source["inputs"]==checksum
    graph = compile_demands(gm)
    search = ReadoutSearch(graph.folda_statistics,vector_plans=True)
    assert search.space.width==source["rank"]
    kinds = dict(d="direct",v="vectors",b="basis",s="split")
    tokens = source["plans"]["folda"]
    graph.folda_statistics = search.build(tuple((tuple(map(int,s[1:])),kinds[s[0]]) for s in tokens))
    row = dict(name=name,seed=seed,shape=list(x.shape),fixture=checksum,masks=masks,plan=tokens,
               rank=source["rank"],pilot=digest(pilot),forward=[])
    return row,gm,graph,pilot,x


def coefficients(old,programs):
    """Reconstruct and bit-compare every physical layout with the chosen plan."""
    result = []
    for i in range(len(old.groups)):
        ids,e,d,b = parameters(old,i)
        r,k = e.shape
        expected = torch.cat([b,e.reshape(-1)]+([] if d is None else [d.t().reshape(-1)]))
        for key,g in programs.items():
            if key=="old":
                continue
            m = g.folda_statistics
            if isinstance(m,Groups):
                assert m.ids[i]==ids
                m = m.parts[i]
            assert tuple(old.keep[j] for j in ids)==m.keep and m.desc.tolist()==[[k,r]]
            actual = m.packed
            if key.startswith("pack"):
                a = len(ids)
                mat = actual[a:a+k*r].reshape(k//32,r,32).transpose(0,1)
                actual = torch.cat([actual[:a],mat.reshape(-1),actual[a+k*r:]])
            assert torch.equal(actual.view(torch.int64),expected.view(torch.int64))
        result.append(dict(ids=ids,r=r,sha256=digest(expected)))
    return result


def experiment(name,seed,lib):
    row,gm,old,pilot,x = replay(name,seed)
    refs = gm(x),copy.deepcopy(gm).double()(x.double())
    start = now()
    programs = fixed_graphs(old,pilot,lib)
    row["lower_ns"] = now()-start
    row["coefficients"] = coefficients(old.folda_statistics,programs)
    start = now()
    auto,samples = price(programs,pilot,seed=seed+83)
    row["calibration_ns"] = now()-start
    row["auto"],row["samples"] = auto,samples

    def validate():
        errors = {}
        for key,g in programs.items():
            try:
                errors[key] = check(g(x),refs)
            except ArithmeticError as e:
                errors[key] = e.args[0]
        return errors

    row["pre"] = validate()
    order = list(programs)
    rng = Random(seed+17)
    for _ in range(WARM+ROUNDS):
        rng.shuffle(order)
        values = {}
        for key in order:
            fn = programs[key]
            start = now()
            y = fn(x)
            values[key] = now()-start
            del y
        row["forward"].append(values)
    row["post"] = validate()
    assert auto==min(samples,key=lambda k:median(samples[k][5:]))
    with Path(f"fixed/{name}-{seed}.json").open("x") as f:
        json.dump(row,f,allow_nan=False)
    print(name,seed,auto,max(max(v) for v in row["post"].values()),flush=True)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("requires assertions")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    lib = FixedKernels("fixed.dylib")
    assert lib.blocked
    seed = int(sys.argv[1])
    assert seed in (*SEEDS,127,331,659)
    names = list(READOUTS) if seed in SEEDS else ["D18","D51"]
    Random(seed+91).shuffle(names)
    with torch.inference_mode():
        for name in names:
            experiment(name,seed,lib)
