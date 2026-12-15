"""Exact two-resource scheduling for independent ordered row intervals.

Each interval has a foreground producer, an asynchronous map and a foreground
consumer. A single live temporary stays in place across all three operations.
"""
from dataclasses import dataclass
from typing import NamedTuple


class Piece(NamedTuple):
    start: int
    stop: int
    size: int
    produce: int
    transform: int
    consume: int


@dataclass(frozen=True)
class Pipeline:
    pieces: tuple
    overlap: tuple  # overlap[i] means piece i starts before i-1 is consumed
    offsets: tuple
    extent: int
    time: int

    def events(self):
        """Yield (operation, piece). The worker never has two outstanding jobs."""
        for i, early in enumerate(self.overlap):
            if i and not early:
                yield "wait", i-1
                yield "consume", i-1
            yield "produce", i
            if early:
                yield "wait", i-1
            yield "submit", i
            if early:
                yield "consume", i-1
        yield "wait", len(self.pieces)-1
        yield "consume", len(self.pieces)-1


def _check(p):
    if (not all(isinstance(x, int) for x in p) or not 0 <= p.start < p.stop
            or p.size <= 0 or min(p.produce, p.transform, p.consume) < 0):
        raise ValueError("invalid interval, space or duration")


def materialize(pieces, overlap):
    pieces, overlap = tuple(pieces), tuple(overlap)
    if not pieces or len(pieces) != len(overlap) or overlap[0]:
        raise ValueError("invalid pipeline")
    elapsed = finish = extent = 0
    for i, (p, early) in enumerate(zip(pieces, overlap)):
        _check(p)
        if p.start != (pieces[i-1].stop if i else 0):
            raise ValueError("noncontiguous partition")
        # Replay the foreground and worker clocks independently of the solver.
        prev = pieces[i-1] if i else None
        extent = max(extent, p.size + (prev.size if early else 0))
        if prev and not early:
            elapsed = max(elapsed, finish) + prev.consume
        elapsed += p.produce
        if early:
            elapsed = max(elapsed, finish)
        finish = elapsed + p.transform
        if early:
            elapsed += prev.consume
    # The lifetime conflict graph is a subgraph of a path. Alternate edges
    # of the arena to attain the maximum simultaneous live-byte lower bound.
    offsets = tuple(extent-p.size if i % 2 else 0 for i, p in enumerate(pieces))
    return Pipeline(pieces, overlap, offsets, extent, max(elapsed, finish)+pieces[-1].consume)


def solve(rows, candidates, budget, *, mode="joint"):
    """Minimize modeled finish time under a hard byte cap.

    States ending at a given boundary only need the last size, remaining
    worker time and last consumer duration. No across-tile data dependencies.
    """
    if not isinstance(rows, int) or rows <= 0 or budget <= 0 or mode not in ("joint", "serial", "overlap"):
        raise ValueError("invalid row count, budget or mode")
    edges = {}
    for p in candidates:
        _check(p)
        if p.stop > rows:
            raise ValueError("piece exceeds rows")
        if p.size <= budget:
            edges.setdefault(p.start, []).append(p)
    states = {0: {(0, 0, 0): (0, None)}}
    for start in sorted(edges):
        for p in edges[start]:
            dest = states.setdefault(p.stop, {})
            for (size, remaining, use), (elapsed, path) in states.get(start, {}).items():
                for early in ((False, True) if start else (False,)):
                    if early and (mode == "serial" or size+p.size > budget):
                        continue
                    if start and not early and mode == "overlap":
                        continue
                    if early:
                        end = elapsed + max(remaining, p.produce) + use
                        rest = max(0, p.transform-use)
                    else:
                        end = elapsed + remaining + use + p.produce
                        rest = p.transform
                    key = (p.size, rest, p.consume)
                    if key not in dest or end < dest[key][0]:
                        dest[key] = (end, (path, p, early))
    final = states.get(rows)
    if not final:
        raise ValueError("no feasible partition")
    best = min(final, key=lambda k: final[k][0]+k[1]+k[2])
    elapsed, path = final[best]
    pieces, early = [], []
    while path is not None:
        path, p, flag = path
        pieces.append(p)
        early.append(flag)
    result = materialize(reversed(pieces), reversed(early))
    assert result.time == elapsed + best[1] + best[2] and result.extent <= budget
    return result
