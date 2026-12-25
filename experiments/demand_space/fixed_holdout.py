"""Fresh seeds. Commit to a single fixed two-row schedule before timing."""
import copy
import json
from pathlib import Path
from random import Random
import sys
from time import perf_counter_ns as now

import torch
from tiles import ROOT, fixture, digest, compile_demands, ReadoutSearch, MAIN, WARM, ROUNDS, check
from fixed import coefficients, FixedKernels
from folda.readout_tuning import refine_m4


def experiment(name,seed,kernels):
    gm,validation,x = fixture(name,seed)
    _,m,k,q,rank = MAIN[name]
    tokens, = {tuple(r["plans"]["folda"]) for r in
               map(json.loads,(ROOT/"data/paper/main.jsonl").read_text().splitlines()) if r["name"]==name}
    token, = tokens
    assert token[1:]=="".join(map(str,range(q)))
    old = compile_demands(gm)
    search = ReadoutSearch(old.folda_statistics,vector_plans=True)
    assert search.space.width==rank
    kind = dict(d="direct",v="vectors",b="basis",s="split")[token[0]]
    old.folda_statistics = search.build(((search.full,kind),))
    row = dict(name=name,seed=seed,shape=[m,k],plan=tokens,rank=rank,forward=[],
               fixture=digest(validation,x,gm.fc.weight,gm.fc.bias),
               masks=[digest(getattr(gm,f"v{i}")) for i in range(q)])
    start = now()
    fn,meta = refine_m4(old,validation,gm,kernels=kernels)
    row["startup_ns"] = now()-start
    row["validation"] = meta
    if meta["status"]!="validated":
        return row
    programs = dict(old=old,pack2=fn)
    row["coefficients"] = coefficients(old.folda_statistics,programs)
    refs = gm(x),copy.deepcopy(gm).double()(x.double())
    def validate():
        result = {}
        for key,g in programs.items():
            try:
                result[key] = check(g(x),refs)
            except ArithmeticError as e:
                result[key] = e.args[0]
        return result
    row["pre"] = validate()
    keys,rng = list(programs),Random(seed+97)
    for _ in range(WARM+ROUNDS):
        rng.shuffle(keys)
        sample = {}
        for key in keys:
            f = programs[key]
            start = now()
            y = f(x)
            sample[key] = now()-start
            del y
        row["forward"].append(sample)
    row["post"] = validate()
    return row


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("requires assertions")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    lib = FixedKernels("fixed.dylib")
    seed = int(sys.argv[1])
    assert seed in (19603,19609,19661)
    names = list(MAIN)
    Random(seed+99).shuffle(names)
    with torch.inference_mode():
        for name in names:
            row = experiment(name,seed,lib)
            with Path(f"holdout/{name}-{seed}.json").open("x") as f:
                json.dump(row,f,allow_nan=False)
            print(name,seed,row["validation"]["status"],flush=True)
