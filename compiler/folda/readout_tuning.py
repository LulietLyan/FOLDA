"""Process-local tuning of one group of frozen readouts on a CPU."""
import copy
from random import Random
from statistics import median
from time import perf_counter_ns

import torch

from .demand_groups import ReadoutSearch


class ReadoutTuner:
    """Reuse only the execution mode. Each graph proves its own dependencies.

    Use one tuner per fixed CPU, library build and affinity. The measured scope
    is the entire readout group including the FP64 input conversion and decoding.
    """
    def __init__(self):
        self._modes = {}

    def select(self, search: ReadoutSearch, x):
        search.module._check_input(x)
        width = search.count if search.space is None else search.space.width
        options = tuple(search.options(search.full))
        key = (*x.shape,search.count,width,torch.get_num_threads(),options)
        if key in self._modes:
            return self._modes[key], {}
        programs = {kind:search.build(((search.full,kind),)) for kind in options}
        samples = {kind:[] for kind in options}
        rng = Random(19763)
        order = list(options)
        for _ in range(26):
            rng.shuffle(order)
            for kind in order:
                fn = programs[kind]
                start = perf_counter_ns()
                result = fn(x)
                samples[kind].append(perf_counter_ns()-start)
                del result
        mode = min(options,key=lambda k:median(samples[k][5:]))
        self._modes[key] = mode
        return mode,samples

    def build(self, search: ReadoutSearch, x):
        mode,_ = self.select(search,x)
        return search.build(((search.full,mode),))


def compile_tiled(gm, pilot, validation, *, kernels=None, grain=64):
    """Opt in on a deterministic, single-input, frozen FX inference graph.

    Price full forwards on pilot. Check the chosen program against two
    independent evaluations on a held-out input. Return the original graph
    on pattern rejection or failed numerical checks. A sample is not a
    bound for future inputs. No cross-graph cache of physical plans.
    """
    from .demand import compile_demands
    from .readout_tiles import candidates, price

    graph = compile_demands(gm)
    if graph is None or sum(n.op=="placeholder" for n in gm.graph.nodes)!=1:
        return gm,{"status":"unsupported"}
    module = graph.folda_statistics
    for x in (pilot,validation):
        module._check_input(x)
    if pilot.shape!=validation.shape or torch.equal(pilot,validation):
        raise ValueError("use distinct calibration and validation inputs of the same shape")
    search = ReadoutSearch(module,vector_plans=True)
    programs = {}

    def include(key,fn):
        g = copy.deepcopy(graph)
        g.folda_statistics = fn
        programs[key] = g

    for kind in search.options(search.full):
        include(kind,search.build(((search.full,kind),)))
    for key,fn,_ in candidates(search,kernels,grain):
        include(key,fn)
    name,samples = price(programs,pilot)
    result = programs[name]
    meta = dict(plan=name,pilot_ns=samples,rank=search.space.width)

    return validate_graph(result,gm,validation,meta)


def validate_graph(result,gm,validation,meta):
    """Check outputs of a sampled full graph, including the unmodified suffix."""
    def error(actual,ref,dtype):
        if isinstance(ref,tuple) and isinstance(actual,tuple) and len(ref)==len(actual):
            return max((error(a,b,dtype) for a,b in zip(actual,ref)),default=float("inf"))
        if not (isinstance(actual,torch.Tensor) and isinstance(ref,torch.Tensor) and
                actual.shape==ref.shape and actual.dtype==torch.float32 and ref.dtype==dtype and
                actual.device==ref.device and actual.is_contiguous() and actual.numel() and
                torch.isfinite(actual).all() and torch.isfinite(ref).all()):
            return float("inf")
        return float((actual.double()-ref.double()).abs().max())

    value = result(validation)
    meta["fp32"] = error(value,gm(validation),torch.float32)
    meta["fp64"] = error(value,copy.deepcopy(gm).double()(validation.double()),torch.float64)
    if max(meta["fp32"],meta["fp64"])>=1e-4:
        return gm,dict(meta,status="rejected")
    return result,dict(meta,status="validated")


def refine_m4(graph,validation,original,*,kernels):
    """Specialize an existing fixed-shape Grouped graph without timing a pilot.

    Returns the unrefined graph when the
    packed implementation cannot be used. If validation fails, return the
    original pre-FOLDA program. This is an opt-in M4 inference policy.
    """
    from types import SimpleNamespace
    from .readout_fixed import fixed_graphs
    if original.training or validation.ndim!=2:
        raise ValueError("requires frozen graphs and inputs of the target shape")
    if kernels is None or kernels.blocked is None or validation.size(0)%2 or validation.size(1)%32:
        return graph,dict(status="unchanged",plan="old")
    # Supply a view of the kernel registry with one eligible implementation.
    only = SimpleNamespace(modes={},blocked=SimpleNamespace(
        run=kernels.blocked.run,modes={"pack2":2}))
    program = fixed_graphs(graph,validation,only).get("pack2")
    if program is None:
        return graph,dict(status="unchanged",plan="old")
    graph.folda_statistics._check_input(validation)
    return validate_graph(program,original,validation,dict(plan="pack2"))
