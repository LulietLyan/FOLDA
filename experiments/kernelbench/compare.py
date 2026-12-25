import sys, json, os, traceback, random, gc
from pathlib import Path
import torch
import torch._inductor.config as cfg
from torch._dynamo.utils import counters
from bench import raw, load, timed, now
from dense import error, truth64
from folda.consumer import discover
from folda.torch_cpu import compile_region
from native import build

def run(row,seed):
    i=row["id"]
    dest=raw/f"{i}-{seed}.json"
    if dest.exists():
        return
    rec=dict(id=i,seed=seed,pid=os.getpid(),freezing=cfg.freezing,first_ns={},error={},rounds=[])
    print(seed,i,flush=True)
    try:
        model,args=load(row,seed)
        rng=random.Random(1000*i+seed)
        names=["folda","inductor"]
        rng.shuffle(names)
        rec["first_order"]=names[:]
        funcs={}
        outputs={}
        for name in names:
            rec["phase"]=name
            counters.clear()
            start=now()
            if name=="folda":
                g=torch.fx.symbolic_trace(model)
                region=discover(g)
                backend="contract" if region.reduction else "accelerate"
                net,kernel,tag=compile_region(g,region,build,backend)
                _,prep=timed(kernel.prepare)
                rec.update(backend=backend,prepare_ns=prep,tag=tag)
            else:
                net=torch.compile(model,backend="inductor",fullgraph=True,dynamic=False)
            funcs[name]=lambda fn=net:fn(*args)
            outputs[name]=funcs[name]()
            rec["first_ns"][name]=now()-start
            if name=="inductor":
                rec["dynamo"]=dict(counters["stats"])
                rec["breaks"]=sum(counters["graph_break"].values())
                assert rec["dynamo"].get("unique_graphs",0)==1 and rec["breaks"]==0
        rec["phase"]="check"
        ref=model(*args)
        truth=truth64(model,args,region)
        rec["error"]={name:error(out,truth,ref) for name,out in outputs.items()}
        del outputs,truth,ref
        rec["phase"]="measure"
        for r in range(8):
            rng.shuffle(names)
            rec["rounds"].append({name:timed(funcs[name])[1] for name in names})
        rec["status"]="ok" if all(e["strict"] for e in rec["error"].values()) else "numerical_error"
    except Exception as exc:
        rec.update(status="failed",reason=str(exc)[:1000])
        traceback.print_exc()
    tmp=dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(rec,indent=2)+"\n")
    tmp.replace(dest)
    print(rec["status"],rec.get("reason","")[:140],flush=True)


torch.set_num_threads(4)
torch.set_num_interop_threads(1)
cfg.freezing=True
seed=int(sys.argv[1])
rows=json.loads(Path("catalog.json").read_text())["levels"]["2"]
order=[r for r in rows if r["id"] in (9,12,14,18,51,63,76,86,99)]
assert len(order)==9
random.Random(seed).shuffle(order)
with torch.inference_mode():
    for row in order:
        run(row,seed)
        torch._dynamo.reset()
        gc.collect()
