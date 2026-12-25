"""Two-resource replay on frozen Qwen inputs and a three-reader projection."""
import ctypes as ct
import json
import math
import os
from pathlib import Path
import random
from statistics import median
import sys
from time import perf_counter_ns as now

import torch

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root / "compiler"))
from folda.pipeline import Piece, solve, materialize
from folda.intervals import visible

SEEDS = [16001, 16033, 16057, 16091, 16127]
CASES = [(128, 4, 128, 128, 0), (512, 4, 512, 128, 0), (352, 1024, 64)]
WARM, REPS = 3, 15
TIGHT = os.getenv("FOLDA_TIGHT") == "1"


def counters(methods, rng):
    perf = ct.CDLL("./events.so")
    readings = {}
    events = {"cycles":(0,0), "instructions":(0,1)}
    for event in ("l1d_cache_refill","l2d_cache_refill","l1d_tlb_refill","stall_backend"):
        path = Path("/sys/bus/event_source/devices/armv8_pmuv3_0/events")/event
        if path.exists():
            events[event] = (4,int(path.read_text().strip().split("=")[1],0))
    names = ["joint","fifo","wave","sync96"]
    for tag,(kind,code) in events.items():
        rng.shuffle(names)
        values = {}
        for name in names:
            fn = methods[name]
            fn()
            raw = (ct.c_uint64*3)()
            fd = perf.begin_event(kind,code)
            if fd<0:
                values[name] = None
                continue
            for _ in range(5):
                fn()
            ok = perf.finish_event(fd,raw)
            values[name] = list(raw) if ok==0 else None
        readings[tag] = dict(kind=kind,code=code,values=values)
    return readings


def data_for(shape, seed):
    if len(shape) == 3:
        torch.manual_seed(seed + shape[0]*1000 + sum(shape))
        rows, width, columns = shape
        x = torch.randn(rows, width)
        gain = torch.rand(width) + 0.5
        w = torch.randn(width, 3*columns) / math.sqrt(width)
        data = (x, gain, w)
        values = x.double()
        norm = values * torch.rsqrt(values.square().mean(1, keepdim=True)+1e-6) * gain.double()
        truth = norm @ w.double()
        ref = (x * torch.rsqrt(x.square().mean(1, keepdim=True)+1e-6) * gain) @ w
        return data, None, (ref, truth)
    n = shape[0]
    q,k,v,y = [torch.from_file(f"inputs/{n}-0-{key}.bin", size=n*128*(4 if key in "qy" else 1))
               .view(-1,128) for key in "qkvy"]
    mask = torch.arange(n)[None,:] > torch.arange(4*n)[:,None]//4
    refs = []
    for dtype in (torch.float, torch.double):
        score = q.to(dtype) @ k.to(dtype).T / math.sqrt(128)
        refs.append(score.masked_fill_(mask, -math.inf).softmax(1) @ v.to(dtype))
        assert (refs[-1]-y).abs().max() < 1e-4
    return (q,k,v), visible(n,4,n), (*refs,y)


def lower(plan, rms):
    steps = []
    for op,i in plan.events():
        p = plan.pieces[i]
        start, count, offset = p.start, p.stop-p.start, plan.offsets[i]//4
        if rms:
            for code in {"produce":(), "submit":(-1,), "wait":(-2,), "consume":(0,1,2)}[op]:
                steps.append((code,start,count,offset,i%2))
        else:
            code = {"produce":0, "submit":1, "wait":2, "consume":3}[op]
            steps.append((code,i,0,count,offset))
    tiles = [(p.start,p.stop-p.start,0,p.size//4//(p.stop-p.start)) for p in plan.pieces]
    return steps, tiles


def measure(lib, queue, shape, seed):
    data, spans, refs = data_for(shape, seed)
    rms = spans is None
    rows, width = (shape[0],shape[1]) if rms else (len(spans),shape[2])
    cap = 96 if TIGHT else 128
    quantum = 32 if TIGHT else 64
    budget = 4*cap*width
    output = torch.empty(refs[0].numel()+32)
    arena = torch.empty(budget//4+32)
    scales = torch.empty(rows+32)
    spans_tensor = None if rms else torch.tensor(spans, dtype=torch.int32)
    buffers = [output,arena] if rms else [output,arena,scales]
    ptrs = [x.data_ptr() for x in (*data,*buffers)]
    rng = random.Random(seed+sum(shape))

    def bind(steps, tiles, worker, assist, branches=3):
        commands = torch.tensor(steps, dtype=torch.int32)
        if rms:
            args = [worker,assist,0,width,3*shape[2]//branches,branches,len(steps),commands.data_ptr(),*ptrs]
            return lambda: lib.project(*args) if commands.numel() else -1
        table = torch.tensor(tiles, dtype=torch.int32)
        args = [worker,assist,0,128,len(steps),commands.data_ptr(),table.data_ptr(),spans_tensor.data_ptr(),*ptrs]
        return lambda: lib.attention(*args) if commands.numel() and table.numel() else -1

    def piece(i, count):
        j = min(i+count, rows)
        w = width if rms else ((j+255)//256)*64
        return Piece(i,j,4*(j-i)*w,0,0,0)

    # Calibrate on isolated native stages. Include the cost of entering the
    # native function, record it separately from actual full-forward timing.
    def calibrate(p):
        count = p.stop-p.start
        tiles = [(p.start,count,0,p.size//4//count)]
        if rms:
            commands = [[(-1,p.start,count,0,0)], [(i,p.start,count,0,0) for i in range(3)]]
        else:
            commands = [[(i,0,0,count,0)] for i in (0,1,3)]
        calls = [bind(cmd,tiles,None,0) for cmd in commands]
        times = [[] for fn in calls]
        for rep in range(7):
            for fn, samples in zip(calls,times):
                t = now()
                fn()
                samples.append(now()-t)
        return ([0] if rms else [])+[int(median(x[2:])) for x in times]

    start = now()
    raw = [piece(i,count) for i in range(0,rows,quantum) for count in range(quantum,257,quantum)
           if i+count <= rows or count == quantum]
    choices = [p for p in raw if p.size<=budget]
    costs = {}
    geometry = {}
    for p in choices:
        key = (p.stop-p.start,p.size)
        if key not in costs:
            costs[key] = calibrate(p)
        geometry[p.start,p.stop] = Piece(*p[:3],*costs[key])
    calib = now()-start
    planset = {}
    searches = {}
    for mode in ("serial","overlap","joint"):
        start = now()
        planset[mode] = solve(rows, geometry.values(), budget, mode=mode)
        searches[mode] = now()-start
    for size in ((32,48,64,96) if TIGHT else (64,128,192,256)):
        seq = [piece(i,size) for i in range(0,rows,size)]
        for early in (False,True):
            plan = materialize(seq, [False]+[early]*(len(seq)-1))
            if plan.extent<=budget:
                planset[("pipe" if early else "sync")+str(size)] = plan
    methods, meta = {}, {}
    for name,plan in planset.items():
        steps,tiles = lower(plan,rms)
        threaded = not name.startswith("sync")
        commands = steps if threaded else [s for s in steps if s[0] != (-2 if rms else 2)]
        methods[name] = bind(commands,tiles,queue if threaded else None,int(threaded))
        meta[name] = dict(extent=plan.extent, time=plan.time, flags=plan.overlap,
                          offsets=plan.offsets, steps=commands, tiles=tiles)
    # Same partition and arena as joint, remove overlap and then remove the worker.
    joint = planset["joint"]
    barrier = materialize(joint.pieces,[False]*len(joint.pieces))
    delayed = type(barrier)(barrier.pieces,barrier.overlap,joint.offsets,joint.extent,barrier.time)
    for name,plan in (("barrier",delayed),("passive",joint)):
        steps, tiles = lower(plan,rms)
        methods[name] = bind(steps,tiles,queue,int(name!="passive"))
        meta[name] = dict(extent=plan.extent, steps=steps,tiles=tiles)
    # Same addresses, allow the second descriptor to queue before retiring the first.
    if TIGHT:
        steps,tiles = lower(joint,rms)
        for i in range(1,len(steps)):
            if (steps[i-1][0],steps[i][0]) == ((-2,-1) if rms else (2,1)):
                assert steps[i-1][1] != steps[i][1]
                steps[i-1],steps[i] = steps[i],steps[i-1]
        methods["fifo"] = bind(steps,tiles,queue,1)
        meta["fifo"] = dict(extent=joint.extent,steps=steps,tiles=tiles)
    # Reuse the original cooperative order with the largest equal two-slot block.
    block = cap//2
    from folda.row_graph import projections, attention
    if rms:
        _,steps = projections(rows,width,3,block,True,1)
        tiles = []
    else:
        _,old,events,_ = attention(spans,width,block,block,1,direct=True)
        tiles = [tuple(vars(t).values()) for t in old]
        steps = [(*s,(s[1]%2)*block*width) for s in events]
    methods["wave"] = bind(steps,tiles,queue,1)
    meta["wave"] = dict(extent=budget,steps=steps,tiles=tiles)
    if rms:
        # A merged single call requires a larger temporary, report separately.
        full = torch.empty(rows*width+32)
        ptrs[-1] = full.data_ptr()
        methods["merged"] = bind([(-1,0,rows,0,0),(0,0,rows,0,0)],[],None,0,1)
        meta["merged"] = dict(extent=rows*width*4)
    errors = {}
    snapshots = {}
    def verify():
        for name,fn in methods.items():
            for buf in buffers:
                buf.fill_(math.nan)
            if rms:
                full.fill_(math.nan)
            fn()
            assert all(buf[-32:].isnan().all() for buf in buffers)
            if name=="merged":
                assert full[-32:].isnan().all()
            else:
                assert arena[meta[name]["extent"]//4:].isnan().all()
            result = output[:-32].view_as(refs[0])
            assert result.isfinite().all() and result.dtype==torch.float32
            error = [(result.double()-ref.double()).abs().max().item() for ref in refs]
            assert max(error)<1e-4,(name,error)
            errors[name] = [max(a,b) for a,b in zip(error,errors.get(name,error))]
            value = result.view(torch.int32).clone()
            if name in snapshots:
                assert torch.equal(value,snapshots[name])
            snapshots[name] = value
        for name in (("barrier","passive","fifo") if TIGHT else ("barrier","passive")):
            assert torch.equal(snapshots["joint"],snapshots[name])
    verify()
    names = list(methods)
    times = []
    for rep in range(WARM+REPS):
        rng.shuffle(names)
        sample = {}
        for name in names:
            fn = methods[name]
            t = now()
            taken = fn()
            sample[name] = [now()-t,taken]
        times.append(sample)
    verify()
    events = counters(methods,rng) if TIGHT and sys.platform=="linux" and shape[0]==512 else {}
    return dict(shape=shape, budget=budget, counters=events, calibration_ns=calib, costs=list(geometry.values()),
                search_ns=searches, plans=meta, errors=errors, rounds=times)


def main(seed):
    if not __debug__:
        raise RuntimeError("checks must be enabled")
    torch.set_num_threads(1)
    apple = sys.platform=="darwin"
    lib = ct.CDLL("./native.so")
    if apple:
        assert lib.set_blas_mode(1)
        config = "Accelerate"
    else:
        lib.openblas_get_config.restype = ct.c_char_p
        config = lib.openblas_get_config().decode()
        assert "0.3.34" in config and lib.openblas_get_num_threads()==1
    i,p = ct.c_int,ct.c_void_p
    lib.create_queue.argtypes,lib.create_queue.restype = [i],p
    lib.destroy_queue.argtypes,lib.destroy_queue.restype = [p],None
    lib.project.argtypes = [p]+[i]*6+[p]*6
    lib.attention.argtypes = [p]+[i]*4+[p]*9
    queue = lib.create_queue(8)
    shapes = list(CASES)
    random.Random(seed).shuffle(shapes)
    result = dict(seed=seed, config=config, pid=os.getpid(), torch=torch.__version__, warm=WARM,
                  affinity=None if apple else sorted(os.sched_getaffinity(0)), tests=[])
    try:
        for shape in shapes:
            test = measure(lib,queue,shape,seed)
            result["tests"].append(test)
            print(shape,{n:round(median(r[n][0] for r in test["rounds"][WARM:])/1e3,2)
                         for n in test["plans"]},flush=True)
    finally:
        lib.destroy_queue(queue)
    Path(f"raw/{seed}.json").write_text(json.dumps(result))


if __name__=="__main__":
    main(int(sys.argv[1]))
