"""New graph shapes, paired cold compilation and disjoint test activations."""
from pathlib import Path
from random import Random
from time import perf_counter_ns as now
import json
import ctypes
import os

import torch

from heads import CASES,SEEDS,LIB,create,errors,references
from folda.head_joint import compile_heads

HOLDOUT = {
    "five7": (96,768,5,7,3),
    "five12": (160,1536,5,12,3),
    "five19": (288,768,5,19,3),
    "seven9": (224,2048,7,9,4),
    "seven13": (320,1536,7,13,4),
    "seven23": (160,3072,7,23,4),
}


def compare(name,seed):
    gm,pilot,validation,x,digest = create(name,seed)
    rng = Random(seed+sum(HOLDOUT[name]))
    order = ["all","frontier"]
    rng.shuffle(order)
    entry = dict(name=name,seed=seed,digest=digest,order=list(order))
    methods = {}
    for key in order:
        start = now()
        fn,meta = compile_heads(gm,pilot,validation,LIB,frontier=key=="frontier")
        elapsed = now()-start
        assert fn is not gm and meta["status"]=="validated" and meta["rank"]==HOLDOUT[name][-1]
        entry[key] = dict(meta,total_ns=elapsed,times=[])
        methods[key] = fn
    refs = references(gm,x)
    for key in order:
        entry[key]["pre"] = errors(methods[key],x,refs)
    for _ in range(5+25):
        rng.shuffle(order)
        for key in order:
            fn = methods[key]
            start = now()
            y = fn(x)
            entry[key]["times"].append(now()-start)
            del y
    for key in order:
        entry[key]["post"] = errors(methods[key],x,refs)
    return entry


if __name__=="__main__":
    if not __debug__:
        raise ValueError("assertions required")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    CASES.update(HOLDOUT)
    if os.environ.get("FOLDA_PRELOAD")=="1":
        start = now()
        native = ctypes.CDLL(str(Path(LIB).resolve()))
        load_ns = now()-start
        Path("heads/load_ns").write_text(str(load_ns))
        print("load ns",load_ns)
    with torch.inference_mode(),Path("heads/frontier.jsonl").open("x") as out:
        for seed in SEEDS:
            names = list(HOLDOUT)
            Random(seed+131).shuffle(names)
            for name in names:
                r = compare(name,seed)
                print(json.dumps(r,separators=(",",":"),allow_nan=False),file=out,flush=True)
            print(seed,"done",flush=True)
