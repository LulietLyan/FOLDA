"""Restricted graph of row projections and their linear and bilinear observations."""
from dataclasses import dataclass
from itertools import product
from typing import NamedTuple, Optional, Tuple


@dataclass(frozen=True)
class Graph:
    rows: int
    source: int
    hidden: int
    outputs: int
    partner: Optional[int] = None
    rms: bool = False
    rectify: bool = False

    def __post_init__(self):
        if min(self.rows, self.source, self.hidden, self.outputs) <= 0:
            raise ValueError("matrix dimensions must be positive")
        if self.partner is not None and self.partner <= 0:
            raise ValueError("partner width must be positive")
        if self.rms and (self.partner is not None or self.rectify):
            raise ValueError("only a linear readout after RMSNorm is supported")

    def shapes(self):
        shapes = dict(source=(self.rows, self.source), basis=(self.source, self.hidden),
                      reader=(self.hidden, self.outputs))
        if self.partner is not None:
            shapes.update(other=(self.rows, self.partner), second=(self.partner, self.hidden))
        return shapes


class Step(NamedTuple):
    op: str
    left: str
    right: str
    result: str


@dataclass(frozen=True)
class Plan:
    name: str
    block: int
    prepare: Tuple[Step, ...]
    execute: Tuple[Step, ...]
    online_macs: int
    setup_macs: int
    setup_bytes: int
    scratch_bytes: int


def _derive(graph, folded, contraction, joined, block):
    shapes = graph.shapes()
    static, dynamic = [], []
    costs = [0, 0]
    storage = [0, 0]

    def emit(op, left, right, result, constant=False):
        rows, inner = shapes[left]
        columns = inner
        if op in ("mm", "mmt"):
            depth, columns = shapes[right]
            if op == "mmt":
                columns, depth = depth, columns
            assert inner == depth
            costs[constant] += rows * inner * columns
        elif op == "concat":
            assert rows == shapes[right][0]
            columns += shapes[right][1]
        elif op in ("rms", "gate"):
            assert shapes[left] == shapes[right]
            columns = 1
            costs[constant] += rows * inner
        elif op == "scale":
            assert shapes[right] == (rows, 1)
            costs[constant] += rows * inner
        elif op != "relu":
            raise ValueError(op)
        shapes[result] = rows, columns
        (static if constant else dynamic).append(Step(op, left, right, result))
        if result != "output":
            storage[constant] += 4 * (rows if constant else block) * columns
        return result

    hidden = None
    if not folded or contraction in ("direct", "before"):
        hidden = emit("mm", "source", "basis", "hidden")
    if folded:
        emit("mm", "basis", "reader", "linear", True)
    if contraction in ("left", "right"):
        first, second = "basis", ("basis" if graph.rms else "second")
        start, end = "source", ("source" if graph.rms else "other")
        if contraction == "right":
            first, second, start, end = second, first, end, start
        emit("mmt", first, second, "metric", True)
        if joined:
            emit("concat", "linear", "metric", "packed", True)
            emit("mm", start, "packed", "both")
            shapes["projected"] = (graph.rows, graph.outputs)
            shapes["partial"] = (graph.rows, shapes[end][1])
        else:
            emit("mm", start, "metric", "partial")
        left, right = "partial", end
    elif contraction != "none":
        left = hidden
        right = hidden if graph.rms else emit("mm", "other", "second", "partner")
    if contraction != "none":
        emit("rms" if graph.rms else "gate", left, right, "scalar")
    post = contraction not in ("none", "before")
    if not joined:
        value = "source" if folded else hidden
        if graph.rectify:
            value = emit("relu", value, "", "positive")
        if contraction == "before":
            value = emit("scale", value, "scalar", "normal")
        emit("mm", value, "linear" if folded else "reader", "projected" if post else "output")
    if post:
        emit("scale", "projected", "scalar", "output")
    name = ("fold" if folded else "keep") + "_" + contraction
    if joined:
        name += "_joined"
    if block < graph.rows:
        name += "_tile" + str(block)
    return Plan(name, block, tuple(static), tuple(dynamic), costs[0], costs[1], storage[1], storage[0])


def enumerate_plans(graph, *, reassociate=False, immutable=(), tiles=()):
    """Default preserves the given reduction graph. Opt-in candidates need external validation."""
    fixed = set(immutable)
    fold = reassociate and not graph.rectify and {"basis", "reader"} <= fixed
    metric = reassociate and "basis" in fixed and (graph.rms or "second" in fixed)
    if graph.rms:
        contractions = ["before"] + (["direct"] if reassociate else []) + (["left"] if metric else [])
    elif graph.partner is not None:
        contractions = ["direct"] + (["left", "right"] if metric else [])
    else:
        contractions = ["none"]
    blocks = [graph.rows] + sorted({tile for tile in tiles if 0 < tile < graph.rows})
    for folded, contraction in product(range(1 + int(fold)), contractions):
        if folded and contraction == "before":
            continue
        for block in blocks:
            yield _derive(graph, folded, contraction, False, block)
            if folded and contraction == "left":
                yield _derive(graph, folded, contraction, True, block)


def choose(plans, requests, *, setup_limit=None, scratch_limit=None):
    if requests <= 0:
        raise ValueError("expected requests must be positive")
    feasible = (plan for plan in plans
                if (setup_limit is None or plan.setup_bytes <= setup_limit)
                and (scratch_limit is None or plan.scratch_bytes <= scratch_limit))
    return min(feasible, key=lambda plan: (
        plan.online_macs * requests + plan.setup_macs,
        len(plan.execute), -plan.block, plan.setup_bytes, plan.scratch_bytes))
