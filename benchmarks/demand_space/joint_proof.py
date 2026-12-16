"""Measure exact subset search and its relaxation on the same frozen certificate."""
import json
from random import Random
from time import perf_counter_ns as now

from joint_profile import environment
import torch
from joint import fixture,compile_demands,ReadoutSearch,Surface,Planner,label
from folda.readout_joint import compile_joint


def compare(r,engines,surface):
    data,gm,x = fixture(r["name"],r["seed"])
    assert r["fixture"]==data["fixture"] and r["masks"]==data["masks"]
    graph = compile_demands(gm)
    search = ReadoutSearch(graph.folda_statistics,vector_plans=True)
    record = dict(name=r["name"],seed=r["seed"],profile=r["profile"],full=[],bound=[])
    rng = Random(30011+r["seed"])
    methods = ["full","bound"]
    for _ in range(3+11):
        rng.shuffle(methods)
        for method in methods:
            # Same global projection and rank, initially empty subset/price caches.
            search.subspace.cache_clear()
            start = now()
            planner = Planner(search,x,engines,surface)
            if method=="bound":
                cost,plan,proof = planner.certified()
            else:
                cost,plan = planner.solve()
            elapsed = now()-start
            record[method].append(elapsed)
            assert label(plan)==r["plans"]["joint"] and cost==r["predicted_ns"]
    record.update(proof)
    record.update(plan=label(plan),predicted_ns=cost)
    if r["seed"]==19417:
        fn,meta = compile_joint(gm,x,engines=engines,surface=surface)
        assert fn is not gm and meta["status"]=="validated" and label(meta["plan"])==record["plan"]
        record["check"] = [meta["fp32"],meta["fp64"]]
        if r.get("portable"):
            fn,meta = compile_joint(gm,x,engines=engines,surface=surface,native_only=True)
            assert fn is not gm and meta["status"]=="validated" and label(meta["plan"])==r["plans"]["native"]
            record["native_check"] = [meta["fp32"],meta["fp64"]]
    return record


if __name__=="__main__":
    folder,engines = environment()
    surface = Surface(json.loads((folder/"profile.json").read_text()))
    names = sorted((folder/"runs").glob("*.json"))
    Random(24059).shuffle(names)
    with (folder/"proof.jsonl").open("x") as f,torch.inference_mode():
        for path in names:
            record = compare(json.loads(path.read_text()),engines,surface)
            print(json.dumps(record,separators=(",",":"),allow_nan=False),file=f,flush=True)
    print(len(names),"paired comparisons")
