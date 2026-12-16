"""Lower a frozen affine region into per-panel measurements and recovery.

A plan spans the full consumer set. Along K, each panel can use a different
basis. Reconstruct partials in double, then add the one bias vector. Native
execution is opt-in, independent of the existing library paths.
"""
import ctypes as ct
from dataclasses import dataclass
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter_ns

import torch
from torch import nn

from .demand_space import factor


@dataclass(frozen=True)
class Panel:
    start: int
    stop: int
    rows: tuple
    decoder: tuple

    @property
    def macs(self):
        return (self.stop-self.start+len(self.decoder))*len(self.rows)


def panel(start, stop, space):
    rows = space.selected
    return Panel(start,stop,rows,space.decoder if len(rows)<len(space.decoder) else ())


def layouts(search, grain=64):
    """Enumerate exact product layouts, coalescing identical adjacent decoders."""
    if type(grain) is not int or grain<1:
        raise ValueError("positive integer panel width required")
    q,k = search.count,search.width
    direct = (Panel(0,k,search.full,()),)
    yield "direct",direct
    space = search.space
    if space is None:
        return
    global_plan = (panel(0,k,space),)
    if global_plan!=direct:
        yield "basis",global_plan
    if grain>=k or not space.width or search.proof!="product":
        return
    # Rank on a subset of columns lower-bounds the panel rank. If it
    # matches the global rank, restriction preserves every row relation.
    matrix = search.module.packed[:,:k]
    local = []
    for start in range(0,k,grain):
        stop = min(k,start+grain)
        sample = matrix[:,start:min(start+max(q,8),stop)]
        part = factor(sample.tolist())
        if part.width==space.width:
            part = space
        elif sample.size(1)<stop-start:
            part = factor(matrix[:,start:stop].tolist())
        block = panel(start,stop,part)
        if local and (block.rows,block.decoder)==(local[-1].rows,local[-1].decoder):
            block = Panel(local.pop().start,stop,block.rows,block.decoder)
        local.append(block)
    if tuple(local)!=global_plan:
        yield "panels",tuple(local)


def pack(module, plan):
    """Only retain selected weights, the small decoders and the final biases."""
    data = [module.packed[:,-1]]
    desc = []
    start = 0
    q,k = module.packed.shape
    for tile in plan:
        r = len(tile.rows)
        if (tile.start!=start or not start<tile.stop<=k-1 or
                list(tile.rows)!=sorted(set(tile.rows)) or any(j<0 or j>=q for j in tile.rows)):
            raise ValueError("invalid panel")
        if r<q and (len(tile.decoder)!=q or any(len(row)!=r for row in tile.decoder)):
            raise ValueError("invalid decoder")
        if r==q and tile.decoder:
            raise ValueError("direct panels require identity order")
        start = tile.stop
        data.append(module.packed[list(tile.rows),tile.start:tile.stop].reshape(-1))
        if r and r<q:
            data.append(module.packed.new_tensor([float(d) for row in tile.decoder for d in row]))
        desc.append((tile.stop-tile.start,r))
    packed = torch.cat(data)
    if start!=k-1 or not torch.isfinite(packed).all():
        raise ValueError("incomplete or nonfinite plan")
    return torch.tensor(desc,dtype=torch.int32,device="cpu"),packed


def route(plan, q):
    """Key accumulation by exact decoder column before conversion to FP64."""
    slots = {}
    mapping = []
    for tile in plan:
        if (tile.stop-tile.start)%32:
            return None
        ids = []
        for j in range(len(tile.rows)):
            col = (tuple(row[j] for row in tile.decoder) if tile.decoder else
                   tuple(int(i==j) for i in range(q)))
            ids.append(slots.setdefault(col,len(slots)))
        mapping.append(tuple(ids))
        if len(slots)>16:
            return None
    if not slots or len(slots)==sum(map(len,mapping)):
        return None
    return tuple(slots),tuple(mapping)


def indexed_pack(module,plan,routing):
    columns,slots = routing
    desc = [[len(columns)]+[0]*7]
    data = [module.packed[:,-1],module.packed.new_tensor(
        [float(x) for row in zip(*columns) for x in row])]
    for tile,indices in zip(plan,slots):
        desc.append([tile.stop-tile.start,len(indices),*indices]+[0]*(6-len(indices)))
        data.append(module.packed[list(tile.rows),tile.start:tile.stop].reshape(-1))
    packed = torch.cat(data)
    if not torch.isfinite(packed).all():
        raise ValueError("nonfinite indexed plan")
    return torch.tensor(desc,dtype=torch.int32,device="cpu"),packed


class Kernels:
    """Explicit trusted local build. No dynamic compilation in inference."""
    def __init__(self, path):
        self.lib = ct.CDLL(str(Path(path).resolve()))
        self.lib.folda_has_sme64.argtypes = []
        self.lib.folda_has_sme64.restype = ct.c_int
        self.run = self.lib.folda_readouts
        self.run.argtypes = [ct.c_int]*5+[ct.c_int64]+[ct.c_void_p]*3+[ct.c_int64,ct.c_void_p]
        self.run.restype = ct.c_int
        self.modes = {"neon1":1,"neon2":2}
        if self.lib.folda_has_sme64():
            self.modes.update(sme1=11,sme2=12)


class TiledReadouts(nn.Module):
    def __init__(self, module, storage, kernels, mode, indexed=False):
        super().__init__()
        self.keep = module.keep
        self.k = module.packed.size(1)-1
        self.register_buffer("desc",storage[0])
        self.register_buffer("packed",storage[1])
        self.call = kernels.run
        base = kernels.modes[mode]
        self.mode = base+((30 if base<10 else 10) if indexed else 0)
        self.indexed = indexed
        self.panels = self.desc.size(0)-int(indexed)

    def forward(self,x):
        q = len(self.keep)
        if (self.training or torch.is_grad_enabled() or x.ndim!=2 or x.size(1)!=self.k
            or not 0<x.numel()<2**31 or x.dtype!=torch.float32 or self.packed.dtype!=torch.double
            or self.desc.dtype!=torch.int32 or self.desc.shape!=(self.panels+int(self.indexed),8 if self.indexed else 2)
            or any(t.layout!=torch.strided or t.device.type!="cpu" or not t.is_contiguous()
                   or t.is_neg() for t in (x,self.desc,self.packed))):
            raise ValueError("requires contiguous FP32 CPU inference and a valid FP64 plan")
        y = x.new_empty((q,x.size(0)))
        ret = self.call(self.mode,x.size(0),self.k,q,self.panels,self.desc.numel(),self.desc.data_ptr(),
                        x.data_ptr(),self.packed.data_ptr(),self.packed.numel(),y.data_ptr())
        if ret:
            raise RuntimeError(f"invalid tile descriptor or unsupported target ({ret})")
        return tuple(row[:,None] if keep else row for row,keep in zip(y.unbind(),self.keep))


def candidates(search, kernels, grain=64):
    """One-group native alternatives for the same search and proof policy."""
    if search.count>6 or kernels is None:
        return
    for name,layout in layouts(search,grain):
        storage = pack(search.module,layout)
        for mode in kernels.modes:
            yield name+"."+mode,TiledReadouts(search.module,storage,kernels,mode).eval(),layout
        if name=="panels":
            routing = route(layout,search.count)
            if routing is None:
                continue
            storage = indexed_pack(search.module,layout,routing)
            for mode in kernels.modes:
                if len(routing[0])*int(mode[-1])>16:
                    continue
                fn = TiledReadouts(search.module,storage,kernels,mode,indexed=True)
                yield "slots."+mode,fn.eval(),layout


def price(programs, pilot, *, seed=19763, warm=5, trials=21):
    """Time complete candidates, including conversion and output restoration."""
    if not programs or warm<0 or trials<=0:
        raise ValueError("empty candidate set or invalid trial count")
    rng = Random(seed)
    keys = list(programs)
    samples = {key:[] for key in keys}
    for _ in range(warm+trials):
        rng.shuffle(keys)
        for key in keys:
            fn = programs[key]
            start = perf_counter_ns()
            y = fn(pilot)
            samples[key].append(perf_counter_ns()-start)
            del y
    return min(programs,key=lambda k:median(samples[k][warm:])),samples


def tune(search, kernels, pilot, *, grain=64):
    """Calibrate only on the caller's pilot. Validate complete outputs separately."""
    search.module._check_input(pilot)
    programs = {k:search.build(((search.full,k),)) for k in search.options(search.full)}
    programs.update((k,fn) for k,fn,_ in candidates(search,kernels,grain))
    key,samples = price(programs,pilot)
    return key,programs[key],samples
