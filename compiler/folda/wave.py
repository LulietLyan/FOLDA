"""Schedule tiled dataflow, then assign byte offsets to inclusive live ranges."""
from collections import Counter
from dataclasses import dataclass
from graphlib import TopologicalSorter
from typing import Hashable

from .lifetime import Event, lifetimes, assign


@dataclass(frozen=True)
class Task:
    """One single-assignment result. Zero bytes means external output only.

    An in-place task replaces its sole input. Async tasks return a completion
    token. External operands and disjoint final output regions are implicit.
    """
    key: Hashable
    tile: int
    inputs: tuple = ()
    size: int = 0
    async_op: bool = False
    inplace: bool = False


@dataclass
class Plan:
    steps: list          # (task key, is completion)
    ranges: dict         # physical owner -> closed event interval
    offsets: dict        # logical value -> byte offset
    peak: int            # simultaneously live bytes
    extent: int          # highest exclusive byte bound
    reuse_gaps: list     # intervening events since last release at same base


def row_frontier(rows, reads, stripe, *, partial=True):
    """Lower independent row-local reads (key, first, stop) to a prefix stream.

    A None key waits for [0, stop). The final wait retires the descriptor.
    Readers must have disjoint outputs, with no cross-row dependencies.
    """
    if rows <= 0 or stripe <= 0:
        raise ValueError("invalid row geometry")
    pieces = []
    for key, first, stop in reads:
        if key is None or not 0 <= first < stop <= rows:
            raise ValueError("invalid read interval")
        for start in range(first, stop, stripe):
            pieces.append((key, start, min(start+stripe, stop)))
    ready = 0
    events = []
    for key, start, stop in sorted(pieces, key=lambda piece: piece[2]):
        if stop > ready:
            ready = stop if partial else rows
            events.append((None, 0, ready))
        events.append((key, start, stop))
    if ready < rows:
        events.append((None, 0, rows))
    return events


def allocate(ranges, sizes, reuse=True, budget=None):
    """First fitting address gap. Sizes include any backend-required padding."""
    live = []  # sorted by address
    offsets, released, gaps = {}, {}, []
    peak = extent = 0
    for key in sorted(ranges, key=lambda v: ranges[v][0]):
        first, last = ranges[key]
        size = sizes[key]
        if size <= 0 or first < 0 or last < first:
            raise ValueError("invalid buffer")
        active = []
        for lo, hi, end in live:
            if end < first:
                released[lo] = end
            else:
                active.append((lo, hi, end))
        live = active
        start = 0 if reuse else extent
        for lo, hi, _ in live:
            if start + size <= lo:
                break
            start = max(start, hi)
        if start in released:
            gaps.append(first - released[start] - 1)
        offsets[key] = start
        live.append((start, start + size, last))
        live.sort()
        peak = max(peak, sum(hi - lo for lo, hi, _ in live))
        extent = max(extent, start + size)
        if budget is not None and extent > budget:
            raise ValueError("allocation exceeds budget")
    return offsets, peak, extent, gaps


def _slots(events, ranges, sizes):
    """Color intervals before laying out addresses, sizing each color separately."""
    slots = assign(events)
    capacity, end, gaps = {}, {}, []
    for v, slot in slots.items():
        capacity[slot] = max(capacity.get(slot, 0), sizes[v])
        first, last = ranges[v]
        if slot in end:
            gaps.append(first - end[slot] - 1)
        end[slot] = last
    base, extent = {}, 0
    for slot, size in capacity.items():
        base[slot] = extent
        extent += size
    return {v: base[s] for v, s in slots.items()}, extent, gaps


def schedule(tasks, ahead=1, delays=None, reuse=True, budget=None, compact=False):
    """Rank by tile plus longest dependency delay. Resolve ties by graph depth.

    Each async edge into a consumer adds 'ahead' waves. Extra per-task delays
    can move individual readers or an entire stage and propagate downstream.
    Wait immediately before the first dependent, draining unused tasks at exit.
    """
    tasks = list(tasks)
    nodes = {t.key: t for t in tasks}
    delays = delays or {}
    if (not nodes or len(nodes) != len(tasks) or not nodes.keys() >= delays.keys()
            or any(not isinstance(d, int) or d < 0 for d in (ahead, *delays.values()))):
        raise ValueError("invalid task keys or delays")
    uses = Counter(v for t in tasks for v in t.inputs)
    for t in tasks:
        if (t.tile < 0 or t.size < 0 or any(v not in nodes or not nodes[v].size for v in t.inputs)
                or (t.inplace and (len(t.inputs) != 1 or uses[t.inputs[0]] != 1
                                    or nodes[t.inputs[0]].size != t.size))):
            raise ValueError("undefined input, invalid size or unsafe destructive update")
    ranks, owner = {}, {}
    for v in TopologicalSorter({t.key: t.inputs for t in tasks}).static_order():
        t = nodes[v]
        wave, depth = t.tile, 0
        for u in t.inputs:
            wave = max(wave, ranks[u][0] + (ahead if nodes[u].async_op else 0))
            depth = max(depth, ranks[u][1] + 1)
        ranks[v] = wave + delays.get(v, 0), depth
        owner[v] = owner[t.inputs[0]] if t.inplace else v

    pending, steps, events = {}, [], []

    def join(v):
        events.append(Event(wait=pending.pop(v)))
        steps.append((v, True))

    for v in sorted(nodes, key=lambda u: (*ranks[u], -nodes[u].tile)):
        t = nodes[v]
        for u in t.inputs:
            if u in pending:
                join(u)
        token = ""
        if t.async_op:
            token = pending[v] = str(len(steps))
        if t.inplace:
            event = Event(updates=(owner[v],), submit=token)
        else:
            event = Event(reads=tuple(owner[u] for u in t.inputs),
                          creates=(v,) if t.size else (), submit=token)
        events.append(event)
        steps.append((v, False))
    for v in list(pending):
        join(v)
    ranges = lifetimes(events)
    sizes = {v: nodes[v].size for v in ranges}
    offsets, peak, extent, gaps = allocate(ranges, sizes, reuse)
    if compact and reuse and extent > peak:
        alternate, bound, distances = _slots(events, ranges, sizes)
        if bound < extent:
            offsets, extent, gaps = alternate, bound, distances
    if budget is not None and extent > budget:
        raise ValueError("allocation exceeds budget")
    return Plan(steps, ranges, {v: offsets[o] for v, o in owner.items() if o in offsets},
                peak, extent, gaps)

def fit(build, blocks, budget):
    """Prefer overlap, then the largest tile whose actual allocation fits.

    build(block, ahead) returns (Plan, ...). Skip identical single-tile
    schedules implicitly by accepting the first fit. No timing feedback.
    """
    blocks = sorted(set(blocks), reverse=True)
    for ahead in (1, 0):
        for block in blocks:
            result = build(block, ahead)
            if result[0].extent <= budget:
                return block, ahead, result
    raise ValueError("no candidate fits the temporary budget")
