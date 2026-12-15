"""Exact linear observations at a graph cut. No tolerance-based rank decisions."""
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import isfinite


def vector(row, n):
    row = tuple(Fraction(x) for x in row)
    if len(row) != n:
        raise ValueError("inconsistent feature width")
    return row


@dataclass(frozen=True)
class Factor:
    # Inputs to decoder: all side measurements followed by selected observations.
    selected: tuple
    decoder: tuple
    pivots: tuple

    @property
    def width(self):
        return len(self.selected)


def factor(rows, side=()):
    """Construct R = D [S; R[J]] over Q, with the fewest additional rows.

    The row indices J select actual observations. The returned pivots witness
    independence of the new rows modulo the supplied side measurements.
    """
    rows, side = tuple(rows), tuple(side)
    if not rows or not len(rows[0]):
        raise ValueError("nonempty observation matrix required")
    n = len(rows[0])
    selected, basis, decoder = [], [], []
    # Each normalized pivot is stored as a combination of original source rows.
    for i, original in enumerate(side+rows):
        v = list(vector(original,n))
        weights = [Fraction(0)] * (len(side)+len(selected))
        for pivot, normalized, combo in basis:
            scale = v[pivot]
            if scale:
                v = [a-scale*b for a,b in zip(v,normalized)]
                for j, value in enumerate(combo):
                    weights[j] += scale*value
        pivot = next((j for j, x in enumerate(v) if x), None)
        if pivot is not None:
            scale = v[pivot]
            if i < len(side):
                unit = i
            else:
                selected.append(i-len(side))
                unit = len(weights)
                weights.append(Fraction(0))
            combo = [-x/scale for x in weights]
            combo[unit] += 1/scale
            basis.append((pivot, [x/scale for x in v], combo))
            weights = [Fraction(j==unit) for j in range(len(weights))]
        if i >= len(side):
            decoder.append(weights)
    count = len(side)+len(selected)
    return Factor(tuple(selected),
                  tuple(tuple(w+[Fraction(0)]*(count-len(w))) for w in decoder),
                  tuple(p for p,_,_ in basis))


def observations(width, *, affine=(), quadratic=(), softmax=()):
    """Linear rows determining affine outputs, scalar quadratics and softmaxes.

    Each quadratic is (Q, a) for h.T @ Q @ h + a.T @ h + c.
    Each softmax is a logits matrix. Fixed offsets need no measurements.
    All outputs listed here must themselves be observable.
    """
    if width < 1:
        raise ValueError("invalid hidden dimension")
    result = [vector(r,width) for r in affine]
    for matrix, linear in quadratic:
        q = tuple(vector(r,width) for r in matrix)
        if len(q) != width:
            raise ValueError("quadratic must be square")
        result.append(vector(linear,width))
        result.extend(tuple(q[i][j]+q[j][i] for j in range(width)) for i in range(width))
    for logits in softmax:
        a = [vector(r,width) for r in logits]
        if not a:
            raise ValueError("missing logits")
        result.extend(tuple(x-y for x,y in zip(r,a[0])) for r in a[1:])
    return tuple(result) or ((Fraction(0),)*width,)


def attention_observations(keys, values):
    """Rows spanning the query demand of softmax(Kh) @ V for fixed K,V.

    Exact small-instance oracle. Equal key sums must be collected *before*
    taking row spans, because their directional derivatives can cancel.
    """
    keys, values = tuple(keys), tuple(values)
    if not keys or len(keys) != len(values) or not len(keys[0]) or not len(values[0]):
        raise ValueError("expected a nonempty head")
    n, d = len(keys[0]), len(values[0])
    keys = [vector(k, n) for k in keys]
    values = [vector(v, d) for v in values]
    buckets = {}
    for i, a in enumerate(keys):
        for j in range(i):
            b = keys[j]
            u = tuple(x+y for x, y in zip(a, b))
            if u not in buckets:
                buckets[u] = [[Fraction(0)]*n for _ in range(d)]
            for row, v, w in zip(buckets[u], values[i], values[j]):
                if v != w:
                    for col, (x, y) in enumerate(zip(a, b)):
                        row[col] += (v-w)*(x-y)
    return tuple(tuple(r) for m in buckets.values() for r in m if any(r)) or ((Fraction(0),)*n,)


def partition(count, alternatives):
    """Exact minimum additive cost for small consumer sets.

    alternatives(indices) yields (nonnegative cost, opaque implementation).
    Groups may be rejected by yielding nothing. No cross-group overlap.
    """
    if not isinstance(count,int) or count<=0:
        raise ValueError("positive consumer count required")

    @lru_cache(None)
    def best(mask):
        if not mask:
            return 0, ()
        first = mask & -mask
        optional = mask ^ first
        part = optional
        result = None
        while True:
            group = first | part
            indices = tuple(i for i in range(count) if group & (1<<i))
            tail = best(mask ^ group)
            if tail is not None:
                for cost, payload in alternatives(indices):
                    if not isfinite(cost) or cost < 0:
                        raise ValueError("invalid group cost")
                    total = cost+tail[0]
                    if result is None or total < result[0]:
                        result = total, ((indices,payload),)+tail[1]
            if not part:
                return result
            part = (part-1)&optional

    result = best((1<<count)-1)
    if result is None:
        raise ValueError("no feasible partition")
    return result
