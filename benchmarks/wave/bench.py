"""Apple M4 full forward measurements. Run inside the snapshot."""
import ctypes as ct
import json
import math
import os
from pathlib import Path
import random
import sys
from time import perf_counter_ns as now
import torch

import gqa
from cases import SHAPES, ROUNDS, methods, BLOCKS, BUDGET
from folda.wave import fit
from folda.lifetime import color
from folda.intervals import visible
from folda.row_graph import projections, attention

lib = gqa.lib
lib.project.restype = lib.attention.restype = None
lib.project.argtypes = [ct.c_int]*6 + [ct.c_void_p]*6
lib.attention.argtypes = [ct.c_int]*5 + [ct.c_void_p]*9


def stats(p):
    return dict(peak=p.peak, extent=p.extent, gaps=p.reuse_gaps)


def serialize(steps, submit, wait, paired=False):
    """Move each join immediately after launch, preserving every address."""
    def key(s):
        return s[0] if paired else s
    joins = {key(s)[1]: s for s in steps if key(s)[0] == wait}
    out = []
    for s in steps:
        op, i = key(s)[:2]
        if op != wait:
            out.append(s)
        if op == submit:
            out.append(joins.pop(i))
    assert not joins and len(out) == len(steps)
    return out


class Run:
    def __init__(self, fn, args, tables, inputs, work, output, start, meta, shared=None):
        assert max(work, output, *(t.numel() for t in inputs)) < 2**31
        tables = [torch.tensor(t, dtype=torch.int32) for t in tables]
        self.meta = dict(meta, plan_ns=now()-start, work_bytes=work*4)
        self.buf, self.out = shared or [torch.full((n+32,), float("nan")) for n in (work, output)]
        self.refs = tables + inputs + [self.out, self.buf]
        self.fn = fn
        self.args = (*args, *(t.data_ptr() for t in self.refs))

    def __call__(self):
        self.fn(*self.args)
        return self.y


def projection_plan(m, k, block, workers=0, ahead=0, delays=(), reuse=True):
    plan, steps = projections(m, k, 3, block, workers > 0, ahead, delays, reuse)
    return block, workers, ahead, plan, steps


def project(x, gain, weights, packed, options):
    m, k = x.shape
    n = weights.size(1)//3
    start = now()
    if options is None:
        steps, workers, size, meta = [], 0, m*k, {}
    else:
        if isinstance(options, str):
            def build(b, a):
                return projections(m, k, 3, b, True, a)
            block, ahead, (plan, steps) = fit(build, BLOCKS, BUDGET)
            workers = 3
            if options == "matrix":
                block, workers, ahead, plan, steps = projection_plan(m, k, block)
            elif options == "fresh":
                plan, steps = projections(m, k, 3, block, True, ahead, reuse=False)
        else:
            block, workers, ahead, plan, steps = projection_plan(m, k, *options)
        if options == "wait":
            steps = serialize(steps, -1, -2)
        size = plan.extent//4
        meta = dict(stats(plan), block=block, workers=workers, ahead=ahead, steps=steps)
        if options == "wait":
            meta.update(gaps=[])
    run = Run(lib.project, (m, k, n, 3, workers, len(steps)), [steps],
              [x, gain, packed if steps else weights], size+m, 3*m*n, start, meta)
    run.y = (run.out[:-32].view(3, m, n) if steps else
             run.out[:-32].view(m, 3, n).transpose(0, 1))
    return run


def attend(q, k, v, spans, name, options):
    if name.startswith("acc"):
        return gqa.Native(q, k, v, spans, False, int(name[3:]), True, 3)
    if name in ("old", "stream"):
        return gqa.Placed(q, k, v, spans, stripe=16 if name == "old" else 0,
                          limit=0 if name == "old" else 1 << 20, early=True)
    start = now()
    rows, d = q.shape
    s = len(k)
    if isinstance(options, str):
        def build(b, a):
            return attention(spans, s, b, 16, a, compact=True)
        block, ahead, (p, tiles, steps, offsets) = fit(build, BLOCKS, BUDGET)
    else:
        block, _, ahead = options[:3]
        p, tiles, steps, offsets = attention(spans, s, *options)
    desc = [list(vars(t).values()) for t in tiles]
    size = p.extent//4
    if options == "wait":
        steps, offsets = zip(*serialize(list(zip(steps, offsets)), 1, 2, paired=True))
    meta = dict(stats(p), steps=steps, offsets=offsets, tiles=desc, workers=3,
                block=block, ahead=ahead)
    if options == "wait":
        # Joining right after submit changes completion time, but each
        # score is still live through its last value call in the same order.
        meta["gaps"] = []
    run = Run(lib.attention, (s, d, 3, len(steps), size), [spans, desc, steps, offsets],
              [q, k, v], 2*s*d+size+3*s+rows, (rows+15)//16*16*d, start, meta)
    run.y = run.out[:rows*d].view(rows, d)
    return run


def address_runs(q, k, v, spans, specs):
    """One physical workspace and output. Only event offsets change."""
    runs = {}
    rows, d = q.shape
    s = len(k)
    shared = None
    for name in specs:
        if name == "acc128":
            continue
        start = now()
        advance = range(2, (rows+127)//128, 4) if name in ("low", "recent", "ring") else ()
        p, tiles, steps, original = attention(spans, s, *specs[name], advance=advance)
        desc = [list(vars(t).values()) for t in tiles]
        cap = max(t.area for t in tiles)
        tmp = 16*s if "low" in specs else max((t.hi-t.lo)*16 for t in tiles)
        size = 3*cap + tmp
        if name == "small":
            # Use the very same backing allocation and transpose address.
            size = runs["pair"].meta["arena_bytes"]//4
        ranges = {i: p.ranges[i, 0, 0] for i in range(len(tiles))}
        slots = color(ranges, recent=name == "recent")
        if advance:
            assert len(set(slots.values())) == 3
        if name in ("first", "fixed_tmp"):
            assert p.extent//4 <= 3*cap
        offsets, live = [], {}
        for (op, i, r, m), (raw, packed) in zip(steps, original):
            if name in ("low", "recent", "pair", "small"):
                raw = cap*slots[i]
            if name == "ring":
                raw = cap*(i % 3)
            if name in ("two", "gap", "three"):
                raw = cap * (i % (3 if name == "three" else 2))
                if name == "gap":
                    raw *= 2
            if name == "uneven":
                # Replace (a,b,c,a) by (a,b,a,c) within a band of equal width.
                band, local = divmod(i, 4)
                raw = cap*((band + (0, 1, 0, 2)[local]) % 3)
            if name != "first" and op == 3:
                packed = size-tmp if name != "small" else 3*runs["pair"].meta["capacity"]
            if op != 3:
                packed = raw
            offsets.append((raw, packed))
            t = tiles[i]
            if op == 0:
                assert raw >= 0 and raw+t.area <= size
                assert all(raw+t.area <= a or b <= raw for a, b in live.values())
                live[i] = (raw, raw+t.area)
            assert live[i] == (raw, raw+t.area) and 0 <= raw <= size-t.area
            if op == 3:
                limit = packed + 16*(t.hi-t.lo)
                assert 0 <= packed and limit <= size
                assert all(limit <= a or b <= packed for a, b in live.values())
                if r+m == t.rows:
                    del live[i]
        assert not live
        meta = dict(steps=steps, offsets=offsets, tiles=desc, workers=3, block=specs[name][0],
                    peak=p.peak, capacity=cap, arena_bytes=4*size)
        f = Run(lib.attention, (s, d, 3, len(steps), size), [spans, desc, steps, offsets],
                [q, k, v], 2*s*d+size+3*s+rows, (rows+15)//16*16*d, start, meta,
                shared=shared)
        f.y = f.out[:rows*d].view(rows, d)
        shared = (f.buf, f.out)
        runs[name] = f
    if "uneven" in runs:
        def counts(name):
            plan = runs[name].meta
            return sorted((i//4, a, tiles[i].area)
                          for (op, i, _, _), (a, _) in zip(plan["steps"], plan["offsets"])
                          if op == 0)
        assert counts("three") == counts("uneven")
    assert len({f.args[-2:] for f in runs.values()}) == 1
    if "acc128" in specs:
        runs["acc128"] = attend(q, k, v, spans, "acc128", None)
    return runs


def test(shape, phase, seed):
    torch.manual_seed(seed+shape[0]*1000+sum(shape))
    rng = random.Random(seed+sum(shape))
    specs = methods(shape, phase)
    prep = 0
    if len(shape) == 3:
        m, k, n = shape
        x = torch.randn(m, k)
        gain = torch.rand(k)+0.5
        w = torch.randn(k, 3*n)/math.sqrt(k)
        start = now()
        packed = w.view(k, 3*n//64, 64).permute(1, 0, 2).contiguous()
        prep = now()-start
        xd = x.double()
        norm = xd*torch.rsqrt(xd.square().mean(1, keepdim=True)+1e-6)*gain.double()
        truth = (norm@w.double()).reshape(m, 3, n).transpose(0, 1)
        runs = {a: project(x, gain, w, packed, opts) for a, opts in specs.items()}
        control = "whole"
    else:
        t, g, s, d, window = shape
        q, k, v = [torch.randn(r, d) for r in (t*g, s, s)]
        spans = visible(t, g, s, window)
        truth = gqa.reference(q, k, v, spans)
        if phase in ("address", "period", "pressure"):
            runs = address_runs(q, k, v, spans, specs)
            control = {"address": "first", "period": "three", "pressure": "pair"}[phase]
        else:
            runs = {a: attend(q, k, v, spans, a, opts) for a, opts in specs.items()}
            control = "old"
    rec = dict(shape=shape, prepare_ns=prep, plans={n: f.meta for n, f in runs.items()},
               first={}, error={}, rounds=[])
    names = list(runs)

    snapshots = {}

    def timed(save=False):
        rng.shuffle(names)
        times = {}
        for name in names:
            f = runs[name]
            if save and phase in ("address", "period", "pressure") and isinstance(f, Run):
                f.out.fill_(float("nan"))
                f.buf.fill_(float("nan"))
            start = now()
            f()
            times[name] = now()-start
            if save and phase in ("address", "period", "pressure") and isinstance(f, Run):
                assert f.out[-32:].isnan().all() and f.buf[-32:].isnan().all()
                snapshots[name] = f.y.clone()
        return times

    def check():
        def result(f):
            if isinstance(f, Run):
                assert f.out[-32:].isnan().all() and f.buf[-32:].isnan().all()
                return f.y
            assert f.buf[-32:].isnan().all()
            assert getattr(f, "storage", f.out)[-1].isnan().all()
            return f.out[:-1]
        base = snapshots[control] if snapshots else result(runs[control])
        for name, f in runs.items():
            out = snapshots[name] if name in snapshots else result(f)
            assert out.dtype == torch.float32 and out.shape == truth.shape and out.isfinite().all()
            err = (out.double()-truth).abs().max().item()
            assert err < 1e-4, (name, err)
            rec["error"][name] = max(err, rec["error"].get(name, 0))
            if not name.startswith("acc"):
                assert torch.equal(out.view(torch.int32), base.view(torch.int32)), name

    rec["first"] = timed(True)
    check()
    rec["rounds"] = [timed() for _ in range(sum(ROUNDS[phase]))]
    if phase in ("address", "period", "pressure"):
        timed(True)
    check()
    rec["bitwise"] = True
    return rec


if __name__ == "__main__":
    phase, seed = sys.argv[1], int(sys.argv[2])
    data = dict(phase=phase, seed=seed, pid=os.getpid(), tests=[])
    shapes = SHAPES[phase].copy()
    random.Random(seed).shuffle(shapes)
    with torch.inference_mode():
        for shape in shapes:
            print(seed, shape, flush=True)
            data["tests"].append(test(shape, phase, seed))
            Path(f"raw/{seed}.json").write_text(json.dumps(data)+"\n")
