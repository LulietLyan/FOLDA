"""Read the restricted observation language from an inference FX graph."""
import math
import operator

import torch
from torch.fx import Node

from .forms import Graph


class UnsupportedObservation(ValueError):
    pass


def _require(condition):
    if not condition:
        raise UnsupportedObservation("graph is outside the observation language")


def _is(node, target):
    return isinstance(node, Node) and node.op == "call_function" and node.target == target


def infer_observations(module, examples):
    """Recognize a complete pure graph. Binding names and weight immutability are separate."""
    nodes = list(module.graph.nodes)
    _require(nodes[-1].op == "output" and len(nodes[-1].args) == 1)
    visited = {nodes[-1]}
    tensors = {}

    def bind(node, role, static=False):
        _require(isinstance(node, Node))
        if static:
            _require(node.op == "get_attr")
            parent, _, attribute = node.target.rpartition(".")
            tensor = getattr(module.get_submodule(parent), attribute)
        else:
            _require(node.op == "placeholder" and node.target in examples)
            tensor = examples[node.target]
        _require(isinstance(tensor, torch.Tensor) and tensor.device.type == "cpu" and
                 tensor.dtype == torch.float32 and tensor.ndim == 2 and tensor.is_contiguous())
        visited.add(node)
        tensors[role] = tensor
        return tensor.shape

    def unpack(node, target, count=2):
        _require(_is(node, target) and len(node.args) == count and not node.kwargs)
        visited.add(node)
        return node.args

    def reduce_rows(node, method):
        _require(isinstance(node, Node) and node.op == "call_method" and node.target == method
                 and len(node.args) == 1 and node.kwargs == {"dim": 1, "keepdim": True})
        visited.add(node)
        return unpack(node.args[0], operator.mul)

    expression = nodes[-1].args[0]
    factor = None
    if _is(expression, operator.mul):
        expression, factor = unpack(expression, operator.mul)
        _require(isinstance(factor, Node))
    value, reader = unpack(expression, operator.matmul)
    rectify = _is(value, torch.relu)
    rms = _is(value, operator.mul)
    if rectify:
        value, = unpack(value, torch.relu, 1)
    if rms:
        _require(factor is None)
        value, scale = unpack(value, operator.mul)
        shifted, = unpack(scale, torch.rsqrt, 1)
        mean, epsilon = unpack(shifted, operator.add)
        _require(type(epsilon) is float and epsilon == 1.e-6)
        first, second = reduce_rows(mean, "mean")
        _require(first is value and second is value)
    source, basis = unpack(value, operator.matmul)
    rows, width = bind(source, "source")
    depth, hidden = bind(basis, "basis", True)
    input_width, outputs = bind(reader, "reader", True)
    _require(width == depth and hidden == input_width)
    partner = None
    if factor is not None:
        total, divisor = unpack(factor, operator.truediv)
        _require(type(divisor) is float and divisor == math.sqrt(hidden))
        first, second = reduce_rows(total, "sum")
        _require(first is value)
        other, weight = unpack(second, operator.matmul)
        other_rows, partner = bind(other, "other")
        _require(other_rows == rows and bind(weight, "second", True) == (partner, hidden))
    _require(all(node in visited or node.op == "placeholder" for node in nodes))
    return Graph(rows, width, hidden, outputs, partner, rms, rectify), tensors
