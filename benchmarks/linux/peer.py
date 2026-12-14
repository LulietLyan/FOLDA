"""Paired Relax experiment. See README for the external kernel boundary."""
from pathlib import Path
import copy
import json
import os
import random
import sys

import torch
from bench import blas, compiled, lib, task, timed, validate
from folda.consumer import discover
from residual import reuse_residual
from folda.torch_cpu import compile_region
import relax51


@torch.inference_mode()
def run(seed):
    relax51.register(lib)
    torch.manual_seed(seed+51000)
    model=task.Model(*task.get_init_inputs()).eval()
    x,=task.get_inputs()
    g=torch.fx.symbolic_trace(model)
    region=discover(g)
    assert region.reduction=="mean" and region.terms[0][0]=="-" and len(region.terms)==1
    net,kernel,_=compile_region(g,region,compiled,"contract")
    _,prep=timed(kernel.prepare)
    shared=reuse_residual(net)
    assert "clone" not in str(shared.graph)
    verify=os.environ.get("FOLDA_PHASE")=="verify"
    rec=dict(phase="verify" if verify else "screen",seed=seed,pid=os.getpid(),affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else None,torch=torch.__version__,
             tvm=relax51.tvm.__version__,target=os.environ["TVM_CPU"],
             blas=blas,blas_threads=lib.openblas_get_num_threads() if blas!="Accelerate" else None,
             threads=torch.get_num_threads(),tvm_threads=os.environ["TVM_NUM_THREADS"],
             graph=str(net.graph),shared=str(shared.graph),prep_ns=prep,compile_ns={},tests=[])
    assert rec["threads"]==int(rec["tvm_threads"])
    assert rec["blas_threads"] in (None,rec["threads"])
    rng=random.Random(seed)
    truth_model=copy.deepcopy(model).double()
    for m in (2048,1,64):
        a=x if m==2048 else torch.rand(m,x.size(1))
        funcs=dict(folda=lambda:net(a),reuse=lambda:shared(a))
        for name,p in [("relax",None),("relax_dot",kernel.prepared)]:
            funcs[name],ns=timed(lambda:relax51.build(a,model,p,f"{name}-{m}"))
            rec["compile_ns"][name+str(m)]=ns
        truth=truth_model(a.double())
        ref=model(a)
        test=dict(m=m,first_ns={},errors={},rounds=[])
        names=list(funcs)
        rng.shuffle(names)
        for name in names:
            out,test["first_ns"][name]=timed(funcs[name])
            test["errors"][name]=validate(out,truth,ref)
            del out
        del truth,ref
        for _ in range(18 if verify else 8):
            rng.shuffle(names)
            test["rounds"].append({n:timed(funcs[n])[1] for n in names})
        rec["tests"].append(test)
        print(seed,m,test["errors"],flush=True)
        Path(f"run-{seed}.json").write_text(json.dumps(rec,indent=2)+"\n")


if __name__=="__main__":
    run(int(sys.argv[1]))
