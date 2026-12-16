"""Infer the linear functionals demanded by a whole affine FX subgraph.

Opt-in experiment for immutable parameters and ordinary finite CPU inference
tensors. Arithmetic may reassociate. Unsupported use of a feature vector vetoes
the entire rewrite. The graph downstream of the reductions remains intact.
"""
import copy
import math
import operator
from time import perf_counter_ns

import torch
from torch import fx, nn


def static(gm, arg, n):
    if type(arg) in (int, float) and math.isfinite(arg):
        return float(arg)
    if isinstance(arg, fx.Node) and arg.op == "get_attr":
        value = getattr(gm.get_submodule(arg.target.rpartition(".")[0]), arg.target.split(".")[-1])
        if (isinstance(value, torch.Tensor) and value.shape == (n,) and
                value.dtype == torch.float32 and value.device.type == "cpu" and
                value.layout == torch.strided and torch.isfinite(value).all()):
            return value.detach().double()
    return None


def analyze(gm, root, n):
    # Each edge stores dz/dparent, a scalar or diagonal, and z's local offset.
    edges = {root: ([], 0.)}
    ends = []
    for z in gm.graph.nodes:
        if not any(arg in edges for arg in z.all_input_nodes):
            continue
        if z.op != "call_function" or not z.args:
            return None
        if z.target in (torch.sum, torch.mean):
            if (len(z.args) != 1 or z.args[0] not in edges or
                    set(z.kwargs) - {"dim", "keepdim"} or z.kwargs.get("dim") not in (1, -1)
                    or type(z.kwargs.get("keepdim", False)) is not bool):
                return None
            ends.append(z)
            continue
        if len(z.args) != 2 or z.kwargs:
            return None
        a, b = z.args
        left = isinstance(a, fx.Node) and a in edges
        right = isinstance(b, fx.Node) and b in edges
        if not (left or right):
            return None
        if z.target in (operator.add, operator.sub):
            sign = 1. if z.target is operator.add else -1.
            if left and right:
                edges[z] = ([(a, 1.), (b, sign)], 0.)
                continue
            v = static(gm, b if left else a, n)
            if v is None:
                return None
            edges[z] = ([(a, 1.)], sign*v) if left else ([(b, sign)], v)
        elif z.target is operator.mul and left != right:
            v = static(gm, b if left else a, n)
            if v is None:
                return None
            edges[z] = ([(a if left else b, v)], 0.)
        elif z.target is operator.truediv and left and type(b) in (int, float) and b and math.isfinite(b):
            edges[z] = ([(a, 1./b)], 0.)
        else:
            return None
    if not 0 < len(ends) < n:
        return None
    return edges, ends


def propagate(root, n, edges, ends):
    # Row j holds the coefficients that output j demands from each feature.
    r = len(ends)
    offset = torch.zeros(r, dtype=torch.double, device="cpu")
    need = {}

    def at(node):
        if node not in need:
            need[node] = offset.new_zeros(r, n)
        return need[node]

    for j, end in enumerate(ends):
        at(end.args[0])[j].fill_(1./n if end.target is torch.mean else 1.)
    for node in reversed(edges):
        if node is root or node not in need:
            continue
        coeff = need.pop(node)
        parents, shift = edges[node]
        offset += (coeff * shift).sum(1)
        for parent, factor in parents:
            at(parent).add_(coeff * factor)
    return need[root], offset


def prepare(layer, coeff, offset, *, no_blas=False):
    """Evaluate P = coeff @ W, q = coeff @ b + offset in static storage."""
    weight = layer.weight.detach()
    if weight.layout == torch.sparse_csr:
        # CSR entries use their row to select the same coefficients as dense W.
        row = torch.repeat_interleave(torch.arange(weight.size(0), device="cpu"),
                                      weight.crow_indices().diff().long())
        p = coeff.new_zeros(coeff.size(0), weight.size(1))
        for i in range(0, len(row), 65536):
            block = slice(i, i+65536)
            p.index_add_(1, weight.col_indices()[block].long(),
                         coeff[:, row[block]] * weight.values()[block].double())
    else:
        p = coeff.new_zeros(coeff.size(0), weight.size(1))
        for i in range(0, weight.size(0), 256):
            block = weight[i:i+256].double()
            if no_blas:
                for j in range(len(p)):
                    p[j].add_((coeff[j, i:i+256, None] * block).sum(0))
            else:
                p.addmm_(coeff[:, i:i+256], block)
    if layer.bias is not None:
        bias = layer.bias.detach().double()
        offset += (coeff * bias).sum(1) if no_blas else coeff @ bias
    return torch.cat((p, offset[:, None]), dim=1)


class Statistics(nn.Module):
    def __init__(self, packed, keep, native):
        super().__init__()
        self.register_buffer("packed", packed)
        self.keep = keep
        self.native = native

    def _check_input(self, x):
        k = self.packed.size(1) - 1
        if (torch.is_grad_enabled() or self.training or x.ndim != 2 or x.size(1) != k
                or not 0 < x.size(0)*k < 2**31 or x.device.type != "cpu"
                or x.dtype != torch.float32 or x.layout != torch.strided or not x.is_contiguous()
                or self.packed.dtype != torch.double or self.packed.device.type != "cpu"
                or not self.packed.is_contiguous()):
            raise ValueError("requires contiguous FP32 CPU inference and FP64 coefficients")

    def forward(self, x):
        self._check_input(x)
        k = self.packed.size(1) - 1
        out = []
        for keep, p in zip(self.keep, self.packed):
            if self.native is None:
                y = (x.double().mv(p[:-1]) + p[-1]).float()
            else:
                y = torch.empty(x.size(0), dtype=torch.float32, device="cpu")
                self.native.dot(x.size(0), k, x.data_ptr(), p.data_ptr(), y.data_ptr())
            out.append(y[:, None] if keep else y)
        return tuple(out)


def compile_demands(gm, native=None, *, timings=None, certify_masks=False, no_blas=False):
    """Return a new graph for one eligible linear producer, or None on rejection."""
    start = perf_counter_ns() if timings is not None else None
    if torch.is_grad_enabled() or gm.training:
        raise ValueError("use inference mode with frozen weights")
    if hasattr(gm, "folda_statistics") or any(
            m._forward_pre_hooks or m._forward_hooks for m in gm.modules()):
        return None
    if certify_masks:
        from .demand_space import factor
    for node in gm.graph.nodes:
        if (node.op != "call_module" or len(node.args) != 1 or node.kwargs
                or getattr(node.args[0], "op", None) != "placeholder"):
            continue
        layer = gm.get_submodule(node.target)
        if type(layer) is not nn.Linear or layer.training:
            continue
        w = layer.weight
        if (w.ndim != 2 or min(w.shape) <= 0 or w.device.type != "cpu"
                or w.dtype != torch.float32 or w.layout not in (torch.strided, torch.sparse_csr)
                or (layer.bias is not None and (layer.bias.dtype != w.dtype or
                    layer.bias.device != w.device or layer.bias.shape != (w.size(0),)))):
            continue
        plan = analyze(gm, node, w.size(0))
        if plan is None:
            continue
        edges, ends = plan
        coeff, offset = propagate(node, w.size(0), edges, ends)
        if timings is not None:
            prepared = perf_counter_ns()
        packed = prepare(layer, coeff, offset, no_blas=no_blas)
        if not torch.isfinite(packed).all():
            continue
        if timings is not None:
            rewritten = perf_counter_ns()
        graph = copy.deepcopy(gm.graph)
        names = {z.name: z for z in graph.nodes}
        root = names[node.name]
        module = Statistics(packed, tuple(z.kwargs.get("keepdim", False) for z in ends), native)
        if certify_masks:
            # This certificate applies to the stored masks before contraction.
            # R A[J] W = A W over the reals. Rounded packed rows may disagree.
            if not torch.isfinite(coeff).all():
                continue
            module.mask_space = factor(coeff.tolist())
        with graph.inserting_before(root):
            result = graph.call_module("folda_statistics", (root.args[0],))
            for j, end in enumerate(ends):
                value = graph.call_function(operator.getitem, (result, j))
                old = names[end.name]
                old.replace_all_uses_with(value)
                graph.erase_node(old)
        for z in reversed(edges):
            graph.erase_node(names[z.name])
        for z in list(graph.nodes):
            if z.op == "get_attr" and not z.users:
                graph.erase_node(z)
        graph.lint()
        holder = copy.copy(gm)
        holder._modules = gm._modules.copy()
        holder.add_module("folda_statistics", module)
        result = fx.GraphModule(holder, graph).eval()
        if timings is not None:
            timings.update(analysis=prepared-start, weights=rewritten-prepared,
                           rewrite=perf_counter_ns()-rewritten)
        return result
    return None
