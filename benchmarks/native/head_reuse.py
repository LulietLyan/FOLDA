"""Pair fresh and reused compilation orders on unseen frozen parameters."""
from random import Random
from time import perf_counter_ns as now
from pathlib import Path
import json

import torch

from heads import CASES,SEEDS,create,LIB,errors,references,stress
from folda.head_joint import compile_heads,HeadCache


def prepare(gm,pilot,gate,cache):
    start = now()
    fn,status = compile_heads(gm,pilot,gate,LIB,cache=cache)
    elapsed = now()-start
    assert status["status"]=="validated" and fn is not gm
    packed = [v for v in status["layouts"].values() if v["pack_ns"] is not None]
    return fn,dict(key=status["selected"],hit=status["cache_hit"],total=elapsed,
                   analysis=status["analysis_ns"],factor=status["factor_ns"],
                   pack=sum(p["pack_ns"] for p in packed),layouts=len(packed),
                   tune=status.get("tune_ns",0),gate=status["validation_ns"],
                   errors=[status["fp32"],status["fp64"]],rejected=status["rejected"])


def run(name,seed,cache):
    gm,pilot,validation,x,digest = create(name,seed)
    rng = Random(seed+71)
    order = ["reuse","fresh"]
    rng.shuffle(order)
    result = dict(name=name,seed=seed,digest=digest)
    methods = {}
    for key in order:
        methods[key],result[key] = prepare(gm,pilot,validation,cache if key=="reuse" else None)
    refs = references(gm,x)
    for key in order:
        result[key]["pre"] = errors(methods[key],x,refs)
        result[key]["times"] = []
    for _ in range(5+25):
        rng.shuffle(order)
        for key in order:
            fn = methods[key]
            start = now()
            y = fn(x)
            result[key]["times"].append(now()-start)
            del y
    for key in order:
        result[key]["post"] = errors(methods[key],x,refs)
    return result


if __name__=="__main__":
    if not __debug__:
        raise ValueError("assertions required")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with torch.inference_mode(),Path("heads/reuse.jsonl").open("x") as stream:
        print(stress())
        cache = HeadCache()
        for seed in SEEDS:
            names = list(CASES)
            Random(seed+19).shuffle(names)
            for name in names:
                record = run(name,seed,cache)
                assert record["reuse"]["hit"]==(seed!=SEEDS[0])
                print(json.dumps(record,allow_nan=False,separators=(",",":")),file=stream,flush=True)
            print("reuse",seed,flush=True)
