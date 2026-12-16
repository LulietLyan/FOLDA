"""Specialize the physical execution of an already selected Grouped program.

No access to the original weight projection, factorization or partition search
is required. Encoding rows, decoder coefficients, output order and bias are
copied from the frozen program. All groups keep their exact boundaries.
"""
import copy
from types import SimpleNamespace

import torch
from torch import nn

from .demand_groups import Grouped
from .readout_tiles import Kernels, TiledReadouts, price


class FixedKernels(Kernels):
    def __init__(self,path):
        super().__init__(path)
        self.blocked = None
        if "sme2" in self.modes and hasattr(self.lib,"folda_blocked"):
            fn = self.lib.folda_blocked
            fn.argtypes = self.run.argtypes
            fn.restype = self.run.restype
            self.blocked = SimpleNamespace(run=fn,modes={f"pack{b}":b for b in (2,4,8)})


class Groups(nn.Module):
    def __init__(self,groups,parts):
        super().__init__()
        self.ids = [ids for ids,_ in groups]
        self.parts = nn.ModuleList(parts)

    def forward(self,x):
        out = [None]*sum(map(len,self.ids))
        for ids,fn in zip(self.ids,self.parts):
            for j,y in zip(ids,fn(x)):
                out[j] = y
        return tuple(out)


def parameters(grouped,i):
    ids = grouped.groups[i][0]
    encode = getattr(grouped,f"encode{i}")
    decode = getattr(grouped,f"decode{i}")
    bias = getattr(grouped,f"bias{i}")
    q,r = len(ids),encode.shape[0]
    if ((decode is None and q!=r) or
        (decode is not None and (r>=q or decode.shape!=(r,q))) or
        bias.shape!=(q,) or encode.shape[1]!=grouped.packed.size(1)-1 or
        any(t.dtype!=torch.float64 or t.device.type!="cpu" or not torch.isfinite(t).all()
            for t in (encode,decode,bias) if t is not None)):
        raise ValueError("invalid frozen readout coefficient")
    return ids,encode,decode,bias


def implementations(grouped,pilot,kernels):
    grouped._check_input(pilot)
    if kernels is None or any(len(ids)>6 for ids,_ in grouped.groups):
        return
    m,k = pilot.shape
    modes = {name:[] for name in kernels.modes}
    blocked = kernels.blocked
    if blocked and k%32==0:
        max_rank = max(getattr(grouped,f"encode{i}").size(0) for i in range(len(grouped.groups)))
        modes.update({name:[] for name,b in blocked.modes.items() if m%b==0 and b*max_rank<=16})
    for i in range(len(grouped.groups)):
        ids,encoder,decoder,bias = parameters(grouped,i)
        r = len(encoder)
        if not r:
            return
        module = SimpleNamespace(keep=tuple(grouped.keep[j] for j in ids),packed=grouped.packed)
        desc = torch.tensor([[k,r]],dtype=torch.int32,device="cpu")
        tail = [] if decoder is None else [decoder.t().reshape(-1)]
        flat = torch.cat([bias,encoder.reshape(-1),*tail])
        packed = None
        for name,parts in modes.items():
            if name in kernels.modes:
                fn = TiledReadouts(module,(desc,flat),kernels,name)
            else:
                if packed is None:
                    stripes = encoder.reshape(r,k//32,32).transpose(0,1).reshape(-1)
                    packed = torch.cat([bias,stripes,*tail])
                fn = TiledReadouts(module,(desc,packed),blocked,name)
            parts.append(fn)
    for name,parts in modes.items():
        if len(parts)==1 and grouped.groups[0][0]==tuple(range(len(grouped.keep))):
            yield name,parts[0].eval()
        else:
            yield name,Groups(grouped.groups,parts).eval()


def fixed_graphs(graph,pilot,kernels):
    """Variants of exactly one frozen graph. Preserve its downstream FX nodes."""
    old = getattr(graph,"folda_statistics",None)
    if graph.training or type(old) is not Grouped:
        raise ValueError("requires an evaluated graph with selected Grouped readouts")
    programs = {"old":graph}
    for key,fn in implementations(old,pilot,kernels):
        g = copy.deepcopy(graph)
        g.folda_statistics = fn
        programs[key] = g
    return programs


def refine(graph,pilot,validation,original,*,kernels,seed=19763):
    """Tune only execution, then check the complete graph on a second input.

    original is the frozen FX program before any FOLDA rewrite. An explicit
    rejection returns original, as even the old rewrite may fail the check.
    Use only for deterministic graphs at the measured input shape.
    """
    from .readout_tuning import validate_graph
    if original.training or pilot.shape!=validation.shape or torch.equal(pilot,validation):
        raise ValueError("use frozen graphs and distinct inputs of the same shape")
    programs = fixed_graphs(graph,pilot,kernels)
    graph.folda_statistics._check_input(validation)
    key,times = price(programs,pilot,seed=seed)
    return validate_graph(programs[key],original,validation,dict(plan=key,pilot_ns=times))
