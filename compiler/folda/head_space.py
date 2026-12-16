"""Exact block demands for equally wide, frozen sibling Linear maps."""
from dataclasses import dataclass
from fractions import Fraction
from math import frexp, lcm, ldexp
import numpy as np

from .demand_space import factor


@dataclass(frozen=True)
class HeadPlan:
    selected: tuple
    decoder: tuple

    @property
    def width(self):
        return len(self.selected)


def _witness(weights,space):
    """Verify every coefficient of every relation after clearing denominators.

    Scale FP32 entries by an exact power of two into 47-bit integers. A
    relation is tested only if every partial sum fits signed int64. An
    unsupported exponent spread or multiplier disables sharing.
    """
    maximum = float(np.max(np.abs(weights)))
    if not maximum:
        return None
    scale = ldexp(1.,47-frexp(maximum)[1])
    values = weights.astype(np.float64)*scale
    integers = values.astype(np.int64)
    if not np.array_equal(values,integers):
        raise ArithmeticError("no common bounded dyadic grid")
    for i,row in enumerate(space.decoder):
        if i in space.selected:
            continue
        den = lcm(*(a.denominator for a in row)) if row else 1
        numerators = [int(a*den) for a in row]
        if den+sum(map(abs,numerators))>=2**16:
            raise ArithmeticError("coefficient bound")
        delta = integers[i]*den
        for j,v in zip(space.selected,numerators):
            if v:
                delta -= v*integers[j]
        if delta.any():
            return int(np.argmax(delta!=0))
    return None


def certificate(weights):
    """Find independent block observations by adding counterexample columns.

    Rank here is rank of the vectorized weight blocks, not rank of the
    concatenation along the output axis. No tests on activations infer rank.
    """
    if (weights.ndim!=3 or not 2<=len(weights)<=8 or min(weights.shape)<=0 or
            weights.dtype!=np.float32 or not np.isfinite(weights).all()):
        raise ValueError("expected finite float32 [heads, channels, input]")
    rows = weights.reshape(len(weights),-1)
    columns = list(range(min(len(rows),rows.shape[1])))
    for _ in range(len(rows)+1):
        basis = factor(rows[:,columns].tolist())
        if basis.width==len(rows):
            return basis
        witness = _witness(rows,basis)
        if witness is None:
            return basis
        # A failed relation adds an independent column to the restriction.
        if witness in columns:
            raise ArithmeticError("inconsistent certificate")
        columns.append(witness)
    raise ArithmeticError("rank failed to increase")


def alternatives(q,space):
    """Minimum term-count extension at each width for one fixed decoder.

    Retain the certified basis. Promote extra dependent heads in descending
    order of the number of terms their direct evaluation would replace.
    This does not search other bases or change the remaining decoder rows.
    """
    if space is not None and 0<space.width<q:
        remaining = sorted(set(range(q))-set(space.selected),
                           key=lambda h:(-sum(bool(a) for a in space.decoder[h]),h))
        for extra in range(len(remaining)):
            chosen = space.selected+tuple(remaining[:extra])
            decoder = tuple(
                tuple(Fraction(j==h) for j in chosen) if h in chosen
                else row+(Fraction(0),)*extra
                for h,row in enumerate(space.decoder))
            yield HeadPlan(chosen,decoder)
    yield HeadPlan(tuple(range(q)),tuple(tuple(int(i==j) for j in range(q)) for i in range(q)))
