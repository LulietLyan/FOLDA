"""Same physical two-row kernel, compiled with two weight addressing expressions."""
import copy
import json
from pathlib import Path
from random import Random
import sys
from time import perf_counter_ns as now
from types import SimpleNamespace

import torch
from tiles import MAIN, WARM, ROUNDS, check
from fixed import replay, coefficients, FixedKernels, fixed_graphs


def run(seed):
    flat,packed = FixedKernels("flat.dylib"),FixedKernels("packed.dylib")
    row_kernel = SimpleNamespace(run=flat.blocked.run,modes={"row2":2},blocked=None)
    names = list(MAIN)
    Random(seed+101).shuffle(names)
    for name in names:
        row,gm,old,pilot,x = replay(name,seed)
        a = fixed_graphs(old,pilot,row_kernel)["row2"]
        b = fixed_graphs(old,pilot,packed)["pack2"]
        programs = dict(row2=a,pack2=b)
        row["coefficients"] = coefficients(old.folda_statistics,programs)
        refs = gm(x),copy.deepcopy(gm).double()(x.double())
        row["pre"] = {k:check(g(x),refs) for k,g in programs.items()}
        keys,rng = list(programs),Random(seed+103)
        for _ in range(WARM+ROUNDS):
            rng.shuffle(keys)
            values = {}
            for key in keys:
                fn = programs[key]
                start = now()
                y = fn(x)
                values[key] = now()-start
                del y
            row["forward"].append(values)
        row["post"] = {k:check(g(x),refs) for k,g in programs.items()}
        with Path(f"layout/{name}-{seed}.json").open("x") as f:
            json.dump(row,f,allow_nan=False)


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("requires assertions")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with torch.inference_mode():
        run(int(sys.argv[1]))
