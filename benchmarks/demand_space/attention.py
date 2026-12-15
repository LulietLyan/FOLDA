"""Exact rank witnesses for fixed K,V and every causal prefix of one head."""
import csv
import hashlib
from itertools import combinations
from math import isfinite
from pathlib import Path
import struct
import sys

PRIME = 65521
WIDTH = 128


def residue(x):
    a, b = x.as_integer_ratio()
    return a * pow(b, -1, PRIME) % PRIME


def prove(keys, values, coordinates=6):
    if not keys or not values or coordinates < 1:
        raise ValueError("empty head or coordinates")
    n, width = len(keys), len(keys[0])
    if n < 2 or len(values) != n or not width or any(len(k) != width for k in keys):
        raise ValueError("invalid head")
    if not values[0] or any(len(v) != len(values[0]) or not all(map(isfinite,v)) for v in values):
        raise ValueError("invalid values")
    if values[0] == values[1]:
        raise ArithmeticError("first two values coincide, shortcut inconclusive")

    # A distinct image modulo a prime implies distinct original dyadic sums.
    # A collision in the image would not prove a collision in the original.
    keys = [tuple(map(residue, k)) for k in keys]
    pairs = set()
    for a, b in combinations(keys, 2):
        code = tuple((x+y) % PRIME for x, y in zip(a[:coordinates], b[:coordinates]))
        if code in pairs:
            raise ArithmeticError("projected pair sums collide, inconclusive")
        pairs.add(code)

    # Independence of this prefix witnesses every shorter prefix as well.
    basis = []
    for row in keys[1:width+1]:
        v = [(x-y) % PRIME for x, y in zip(row, keys[0])]
        for pivot, vec in basis:
            a = v[pivot]
            v = [(x-a*y) % PRIME for x, y in zip(v, vec)]
        pivot = next((j for j, x in enumerate(v) if x), None)
        if pivot is None:
            raise ArithmeticError("dependent modular prefix, inconclusive")
        inv = pow(v[pivot], -1, PRIME)
        basis.append((pivot, [(x*inv) % PRIME for x in v]))
    return len(pairs), len(basis)


def audit(root, out):
    checksums = {path:sha for sha, path in (s.split() for s in
                 (root/"inputs.sha256").read_text().splitlines())}
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["tokens","group","width","prime","coordinates","distinct_sums",
                     "last_rank","first_full_prefix","k_sha256","v_sha256"])
    for n in (128, 512):
        data, hashes = [], []
        for what in ("k", "v"):
            path = f"inputs/{n}-0-{what}.bin"
            raw = (root/path).read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            if sha != checksums[path] or len(raw) != 4*n*WIDTH:
                raise ValueError("fixture mismatch")
            data.append(list(struct.iter_unpack(f"<{WIDTH}f", raw)))
            hashes.append(sha)
        pairs, rank = prove(*data)
        writer.writerow([n, 0, WIDTH, PRIME, 6, pairs, rank,
                         WIDTH+1 if rank == WIDTH else "", *hashes])


if __name__ == "__main__":
    audit(Path(sys.argv[1]), sys.stdout)
