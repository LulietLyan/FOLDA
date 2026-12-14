"""Extension study. Select spatial means by graph, before allocating the inputs."""
import copy
import json
import os
from pathlib import Path
import random
import runpy
import traceback
import torch
from bench import load,raw,timed
from native import build
from trace_cpu import trace
from dense import error
from folda.spatial import compile_spatial,discover


def select(row):
    definitions=runpy.run_path(str(Path("tasks")/row["file"]))
    net=definitions["Model"](*definitions["get_init_inputs"]()).eval()
    gm=trace(net)
    (raw/f"trace-{row['id']}.txt").write_text(str(gm.graph)+"\n")
    return discover(gm) is not None


def evaluate(row,seed,rec):
    model,inputs=load(row,seed)
    graph=torch.fx.symbolic_trace(model)
    region=discover(graph)
    assert region is not None
    rec.update(graph=str(graph.graph),inputs=[list(t.shape) for t in inputs],phase="compile")
    (net,kernel,plan),rec["compile_ns"]=timed(lambda:compile_spatial(graph,region,inputs[0],build))
    rec.update(graph_after=str(net.graph),plan=plan,phase="prepare")
    _,rec["prepare_ns"]=timed(kernel.prepare)
    rec["phase"]="validate"
    fn=lambda:net(*inputs)
    y,rec["first_ns"]=timed(fn)
    ref,rec["reference_ns"]=timed(lambda:model(*inputs))
    # Batch separation is legal: fixed running stats and no reduction over batch.
    dbl=copy.deepcopy(model).double()
    truth=torch.cat([dbl(part.double()) for part in inputs[0].split(1)])
    rec.update(error=error(y,truth,ref),torch_error=error(ref,truth,ref),phase="timing")
    rec["rounds"]=[timed(fn)[1] for _ in range(8)]
    rec["status"]="ok" if rec["error"]["strict"] else "numerical_error"


def main(level,seed):
    assert level=="2"
    rows=json.loads(Path("catalog.json").read_text())["levels"][level]
    random.Random(seed).shuffle(rows)
    outcomes={}
    for row in rows:
        if not row["family"].startswith("Conv"):
            continue
        i=row["id"]
        path=raw/f"pool-{i}-{seed}.json"
        if path.exists():
            outcomes[i]="matched"
            continue
        try:
            if not select(row):
                outcomes[i]="no_match"
                continue
        except Exception as e:
            outcomes[i]=repr(e)
            continue
        outcomes[i]="matched"
        print(seed,i,flush=True)
        rec=dict(seed=seed,id=i,pid=os.getpid(),phase="init")
        try:
            evaluate(row,seed,rec)
        except Exception as e:
            traceback.print_exc()
            rec.update(status="failed",reason=repr(e))
        tmp=path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec,indent=2)+"\n")
        tmp.replace(path)
        print(rec["status"],rec.get("reason",""),flush=True)
    (raw/f"selection-{seed}.json").write_text(json.dumps(outcomes,indent=2)+"\n")
