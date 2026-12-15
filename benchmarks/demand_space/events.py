"""Linux diagnostic, separate from the randomized latency experiment."""
import copy
import csv
import ctypes as ct
from pathlib import Path
import random
import sys

import torch
from run import Readouts, check, compile_demands, fx, ReadoutSearch, sample, tag

SEEDS = [17207,17231,17257,17299,17321]
REPEATS = 10


def available():
    yield "cycles",0,0
    yield "instructions",0,1
    for event in ("l1d_cache_refill","l2d_cache_refill","l1d_tlb_refill","stall_backend"):
        path = Path("/sys/bus/event_source/devices/armv8_pmuv3_0/events")/event
        if path.exists():
            yield event,4,int(path.read_text().strip().split("=")[1],0)


def diagnostic(seed,m,k,out,perf):
    torch.manual_seed(seed)
    gm = fx.symbolic_trace(Readouts(k,"two").eval())
    _, x = sample(gm,seed,("two",m,k),True)
    refs = gm(x),copy.deepcopy(gm).double()(x.double())
    graph = compile_demands(gm)
    search = ReadoutSearch(graph.folda_statistics,vector_plans=True)
    rng = random.Random(seed)
    programs = {}
    for kind in search.options(search.full):
        plan = ((search.full,kind),)
        programs[tag(plan)] = search.build(plan)
    names = sorted(programs)
    if names != ["b0123","d0123","s0123","v0123"]:
        raise ValueError(names)
    for event,kind,code in available():
        rng.shuffle(names)
        for name in names:
            graph.folda_statistics = programs[name]
            check(graph(x),refs)
            graph(x)
            data = (ct.c_uint64*3)()
            fd = perf.begin_event(kind,code)
            if fd<0:
                raise RuntimeError(event)
            for _ in range(REPEATS):
                graph(x)
            status = perf.finish_event(fd,data)
            if status or not data[1] or data[1]!=data[2]:
                raise RuntimeError((event,status,list(data)))
            check(graph(x),refs)
            out.writerow([seed,m,k,name,event,kind,code,REPEATS,*data])


if __name__=="__main__":
    assert __debug__
    torch.set_num_threads(1)
    out = csv.writer(sys.stdout,lineterminator="\n")
    out.writerow(["seed","m","k","tag","event","type","code","calls","count","enabled","running"])
    perf = ct.CDLL("./events.so")
    with torch.inference_mode():
        for seed in SEEDS:
            for m,k in [(128,4096),(256,2048),(32,1024)]:
                diagnostic(seed,m,k,out,perf)
