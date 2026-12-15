"""Derive the finite domains and affine paths from a pure inference FX region."""
from dataclasses import dataclass
import math
import operator

import torch
from torch import nn
from torch.fx import Node

from .indexed import Projection, compose


@dataclass(frozen=True)
class Region:
    indices: tuple
    sources: tuple
    gamma: torch.Tensor
    beta: torch.Tensor
    eps: float
    # Positions in the requested output tuple. Visible ancestors remain explicit.
    preserved: tuple
    projected: tuple
    widths: tuple
    linear: Projection


def infer(module, *, frozen=False, reassociate=False):
    """Recognize an embedding sum -> LayerNorm -> affine DAG, independent of layer names."""
    def require(ok):
        if not ok:
            raise ValueError("outside the frozen indexed inference language")

    require(frozen and reassociate and not module.training)
    nodes = list(module.graph.nodes)
    require(nodes[-1].op == "output" and len(nodes[-1].args) == 1)
    values = nodes[-1].args[0]
    outputs = tuple(values) if isinstance(values,(tuple,list)) else (values,)
    require(outputs and all(isinstance(v,Node) for v in outputs))
    covered = {nodes[-1]}
    operators = {}
    for node in nodes:
        if node.op == "call_module":
            m = module.get_submodule(node.target)
            require(type(m) in (nn.Embedding,nn.LayerNorm,nn.Linear) and not m.training
                    and len(node.args)==1 and not node.kwargs and not m._forward_hooks
                    and not m._forward_pre_hooks)
            operators[node] = m

    def weight(t):
        require(t is not None and t.device.type == "cpu" and t.dtype == torch.float32
                and bool(torch.isfinite(t).all()))
        return t.detach()

    paths, ancestors = [], set()
    common = None
    for output in outputs:
        cursor = output
        path = []
        while isinstance(operators.get(cursor),nn.Linear):
            covered.add(cursor)
            op = operators[cursor]
            path.append(Projection(weight(op.weight).T, weight(op.bias) if op.bias is not None
                                   else torch.zeros(op.out_features)))
            cursor = cursor.args[0]
            ancestors.add(cursor)
        require(isinstance(operators.get(cursor),nn.LayerNorm))
        require(common is None or common is cursor)
        common = cursor
        paths.append(tuple(reversed(path)))
    covered.add(common)
    norm = operators[common]
    require(len(norm.normalized_shape)==1 and math.isfinite(norm.eps) and norm.eps>0)
    gamma,beta = weight(norm.weight),weight(norm.bias)
    inputs,tables = [],[]

    def visit(node):
        require(isinstance(node,Node))
        covered.add(node)
        if node.op=="call_function" and node.target in (operator.add,torch.add):
            require(len(node.args)==2 and not node.kwargs)
            visit(node.args[0])
            visit(node.args[1])
            return
        op = operators.get(node)
        require(isinstance(op,nn.Embedding) and op.max_norm is None
                and op.embedding_dim==gamma.numel())
        ids = node.args[0]
        require(isinstance(ids,Node) and ids.op=="placeholder")
        covered.add(ids)
        inputs.append(ids.target)
        tables.append(weight(op.weight))

    visit(common.args[0])
    require(covered==set(nodes))
    keep = tuple(i for i,v in enumerate(outputs) if v in ancestors)
    active = tuple(i for i,v in enumerate(outputs) if v not in ancestors)
    require(active and all(paths[i] and paths[i][0].weight.size(0)==gamma.numel() for i in active))
    linear = compose([paths[i] for i in active])
    return Region(tuple(inputs),tuple(tables),gamma,beta,norm.eps,keep,active,
                  tuple(paths[i][-1].bias.numel() for i in active),linear)
