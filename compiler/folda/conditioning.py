"""Input coordinates for a shared linear readout and a squared norm.

The static bound covers real-valued RMS outputs under the floating-point
model in benchmarks/conditioning. It does not certify agreement with
another floating-point implementation.
"""
from dataclasses import dataclass
from fractions import Fraction
from math import isfinite, isqrt
from operator import mul

import torch


@dataclass(frozen=True)
class Pair:
    anchor: int
    detail: int
    coefficient: float


def validate(pairs, width):
    used = set()
    for pair in pairs:
        for index in (pair.anchor, pair.detail):
            if index in used or index not in range(width):
                raise ValueError("input coordinates must be in range and disjoint")
            used.add(index)
        if not isfinite(pair.coefficient) or torch.tensor(pair.coefficient, dtype=torch.float32).item() != pair.coefficient:
            raise ValueError("requires a finite binary32 coefficient")


def match(basis):
    """Greedy maximal matching by relative least-squares residual, using weights only."""
    if basis.ndim != 2 or basis.dtype != torch.float32 or basis.device.type != "cpu":
        raise ValueError("expected a binary32 CPU matrix")
    values = basis.double()
    gram = values @ values.T
    norms = gram.diagonal()
    scale = norms[:, None] * norms[None, :]
    similarities = gram.square() / scale
    selected = torch.triu(similarities >= 1 - 1 / 256, diagonal=1).nonzero().tolist()
    selected.sort(key=lambda edge: (-float(similarities[tuple(edge)]), *edge))
    used, pairs = set(), []
    for anchor, detail in selected:
        if anchor in used or detail in used:
            continue
        if norms[anchor] < norms[detail]:
            anchor, detail = detail, anchor
        slope = float((gram[anchor, detail] / norms[anchor]).float())
        pairs.append(Pair(anchor, detail, slope))
        used.update((anchor, detail))
    return tuple(pairs)


def change_weights(basis, pairs):
    validate(pairs, basis.size(0))
    rows = basis.to(dtype=torch.float64, copy=True)
    for pair in pairs:
        rows[pair.detail] -= pair.coefficient * rows[pair.anchor]
    return rows


def pack(basis, reader, pairs, *, double_setup=True):
    rows = change_weights(basis, pairs)
    if not double_setup:
        rows = rows.float()
    return torch.cat((rows @ reader.to(rows.dtype), rows @ rows.T), dim=1).float().contiguous()


def _ceil_root(value):
    root = isqrt(value)
    return root + int(root * root != value)


def _upper_root(value):
    scale = 1 << 60
    ratio = value * scale**2
    return Fraction(_ceil_root(-(-ratio.numerator // ratio.denominator)), scale)


def _gamma(operations):
    return Fraction(operations, (1 << 24) - operations)


def _integers(values):
    ratios = [[value.as_integer_ratio() for value in row] for row in values]
    scale = max(denominator for row in ratios for _, denominator in row)
    return [[numerator * (scale // denominator) for numerator, denominator in row] for row in ratios], scale


def _norm_bound(matrix):
    return max(max(sum(row) for row in matrix), max(sum(col) for col in zip(*matrix)))


def _column_norm(matrix):
    return _upper_root(max(sum(item * item for item in column) for column in zip(*matrix)))


@dataclass(frozen=True)
class Bound:
    status: str
    margin: Fraction
    error: Fraction = None

    @property
    def passes(self):
        return self.error is not None and self.error < Fraction(1, 10000)


def rms_bound(basis, reader, packed, pairs):
    """Bound the packed FP32 result against real arithmetic, without observing inputs."""
    width, hidden = basis.shape
    outputs = reader.size(1)
    if (reader.size(0) != hidden or packed.shape != (width, outputs + width)
            or min(width, hidden, outputs) <= 0 or width > 4096 or hidden >= 1 << 24):
        raise ValueError("invalid shape for bound")
    if any(item.dtype != torch.float32 or not bool(torch.isfinite(item).all())
           for item in (basis, reader, packed)):
        raise ValueError("finite FP32 matrices required")
    validate(pairs, width)
    original, base_scale = _integers(basis.tolist())
    readers, read_scale = _integers(reader.T.tolist())
    denominator = max((pair.coefficient.as_integer_ratio()[1] for pair in pairs), default=1)
    rows = [[item * denominator for item in row] for row in original]
    for pair in pairs:
        weight = int(Fraction(pair.coefficient) * denominator)
        rows[pair.detail] = [left - weight * right for left, right in zip(rows[pair.detail], original[pair.anchor])]
    row_scale = base_scale * denominator
    lengths = [_ceil_root(sum(map(mul, row, row))) for row in rows]
    if min(lengths) == 0:
        return Bound("zero direction", Fraction(0))
    gram = [[Fraction(sum(map(mul, first, second)), left * right)
             for second, right in zip(rows, lengths)] for first, left in zip(rows, lengths)]
    margin = min(row[index] - sum(abs(value) for other, value in enumerate(row) if other != index)
                 for index, row in enumerate(gram))
    if margin <= 0:
        return Bound("no positive lower bound", margin)
    exact = [[Fraction(sum(map(mul, row, col)), length * read_scale) for col in readers]
             for row, length in zip(rows, lengths)]
    values = packed.tolist()
    linear = [[Fraction(item) * row_scale / length for item in row[:outputs]]
              for row, length in zip(values, lengths)]
    metric = [[Fraction(item) * row_scale**2 / (left * right)
               for item, right in zip(row[outputs:], lengths)] for row, left in zip(values, lengths)]

    def envelope(ideal, stored, count):
        gamma = _gamma(count)
        return [[abs(actual - expected) + gamma * abs(actual)
                 for expected, actual in zip(before, after)] for before, after in zip(ideal, stored)]

    deviation = _norm_bound(envelope(gram, metric, 4 * width + 2)) / margin
    if deviation >= 1:
        return Bound("energy uncertainty", margin)
    linear_error = _column_norm(envelope(exact, linear, 2 * width + 1))
    amplitude = _column_norm(exact)
    unit = Fraction(1, 1 << 24)
    amplification = ((1 + unit) / (1 - unit))**2 / (1 - deviation)
    error = _upper_root(hidden / margin) * (amplification * linear_error + (amplification - 1) * amplitude)
    return Bound("bounded", margin, error)


def select(basis, reader, *, immutable=False, allow_reassociation=False, max_check_width=16):
    """Return a candidate for further FP32 comparison, never a deployment approval."""
    if not immutable or not allow_reassociation or basis.size(0) >= basis.size(1):
        return "before", ()
    if basis.size(0) > max_check_width:
        return "before", ()
    tried = []
    for name in ("static64", "paired"):
        pairs = () if name == "static64" else match(basis)
        if name == "paired" and not pairs:
            break
        weights = pack(basis, reader, pairs)
        if not bool(torch.isfinite(weights).all()):
            continue
        bound = rms_bound(basis, reader, weights, pairs)
        tried.append((name, weights, pairs, bound))
        if bound.passes:
            return name, tuple(tried)
    return "before", tuple(tried)


def calibrated_choice(candidates, reference_gap, *, separate=True):
    """Screen measured samples only. Unseen requests are not certified.

    Each candidate supplies (key, latency, max_error_vs_fp64, max_error_vs_fp32).
    Use a sum of maxima so accidental error cancellation cannot justify a plan.
    """
    if not isfinite(reference_gap) or reference_gap < 0:
        return None
    feasible = []
    for name, latency, real_error, original_error in candidates:
        if not all(value is not None and isfinite(value) and value >= 0
                   for value in (latency, real_error, original_error)):
            continue
        if max(real_error, original_error) >= 1.e-4:
            continue
        if separate and real_error + reference_gap >= 1.e-4:
            continue
        feasible.append((latency, name))
    return min(feasible)[1] if feasible else None


def inverse_probe(basis, request):
    """Construct a probe by zeroing anchor coordinates of the transformed row."""
    left, right = request
    if left.ndim != 2 or right.ndim != 2 or left.size(0) != right.size(0):
        raise ValueError("expected matching row counts")
    inputs = torch.cat((left, right), dim=1)
    if inputs.size(1) != basis.size(0) or inputs.dtype != torch.float32:
        raise ValueError("expected a binary32 request with the same width as the weights")
    for pair in match(basis):
        inputs[:, pair.anchor] = -pair.coefficient * inputs[:, pair.detail]
    return inputs[:, :left.size(1)].contiguous(), inputs[:, left.size(1):].contiguous()
