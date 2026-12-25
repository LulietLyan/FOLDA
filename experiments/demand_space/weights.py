"""Certify full-rank minors of frozen BF16 weights, without a numerical rank cutoff."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def residues(values, prime):
    # BF16 is a dyadic rational. Transfer its sign, significand and power of
    # two exactly into the prime field. Subnormals have implicit bit zero.
    exponent = (values >> 7) & 255
    if np.any(exponent == 255):
        raise ValueError("nonfinite weight")
    powers = np.array([pow(2, max(e, 1)-134, prime) for e in range(255)], dtype=np.int64)
    mantissa = (values & 127).astype(np.int64) + 128*(exponent != 0)
    mantissa[values >= 32768] *= -1
    return ((mantissa * powers[exponent]) % prime).astype(np.float64)


def inverse(a, p):
    """Schur complements over F_p. A bad leading block just rejects this trial."""
    n = len(a)
    if n <= 32:
        tmp = np.concatenate((a, np.eye(n)), axis=1)
        for k in range(n):
            candidates = np.flatnonzero(tmp[k:,k])
            if not len(candidates):
                raise ArithmeticError("singular pivot block")
            j = k + candidates[0]
            tmp[[j,k]] = tmp[[k,j]]
            row = tmp[k]*pow(int(tmp[k,k]),-1,p) % p
            tmp = (tmp - tmp[:,k:k+1]*row) % p
            tmp[k] = row
        return tmp[:,n:]
    h = n//2
    x = inverse(a[:h,:h],p)
    b = (x @ a[:h,h:]) % p
    c = (a[h:,:h] @ x) % p
    z = inverse((a[h:,h:] - a[h:,:h] @ b) % p,p)
    bz = (b @ z) % p
    return np.block([[(x + bz @ c) % p, (-bz) % p], [(-z @ c) % p, z]])


def certificate(bits):
    n = len(bits)
    if bits.shape != (n,n) or bits.dtype != np.uint16 or n==0:
        raise ValueError("square BF16 minor required")
    for p in (65521, 65519, 65537):
        # Floating-point products only propose the inverse. Its proof uses
        # integer dot products and independently reconstructs the identity.
        if (n+2)*p**2 >= 2**53:
            raise OverflowError("product exceeds exact integer range")
        a = residues(bits,p)
        try:
            inv = inverse(a,p)
        except ArithmeticError:
            continue
        if not np.all(np.isfinite(inv) & (inv==np.floor(inv)) & (inv>=0) & (inv<p)):
            raise ArithmeticError("invalid residue")
        ai, bi = a.astype(np.int64), inv.astype(np.int64)
        for i in range(0,n,128):
            rows = ai[i:i+128]
            prod = np.einsum("ik,kj->ij",rows,bi,optimize=False) % p
            prod[np.arange(len(rows)),i+np.arange(len(rows))] -= 1
            if np.any(prod):
                raise ArithmeticError("inverse test failed")
        return p,hashlib.sha256(inv.astype("<u4").tobytes()).hexdigest()
    raise ArithmeticError("inconclusive, do not infer rank deficiency")


def gguf_reader(base):
    sys.path.insert(0,str(base/"llama-src/gguf-py"))
    import gguf
    reader = gguf.GGUFReader(str(base/"qwen3-4b-f32.gguf"))
    tensors = {t.name:t for t in reader.tensors}
    records = {r["gguf"]:r for r in json.loads((base/"weights.json").read_text())}

    def read(layer,name):
        key = f"blk.{layer}.{name}.weight"
        f = tensors[key].data
        if f.dtype != np.float32 or list(f.shape)!=records[key]["shape"] or np.any(f.view("<u4") & 65535):
            raise ValueError(key)
        bits = (f.view("<u4")>>16).astype("<u2")
        if hashlib.sha256(bits.tobytes()).hexdigest()!=records[key]["sha256_bf16"]:
            raise ValueError("weight hash mismatch")
        return bits

    return read


def main(base, out):
    read = gguf_reader(base)
    writer = csv.writer(out,lineterminator="\n")
    writer.writerow(["layer","rows","outputs","inputs","minor","prime","minor_sha256","inverse_sha256"])
    for layer in (0,17,35):
        for tag in ("attn_k+attn_v","attn_q","ffn_gate","ffn_up"):
            data = np.concatenate([read(layer,name) for name in tag.split("+")])
            n = min(data.shape)
            minor = data[:n,:n].copy()
            p,digest = certificate(minor)
            writer.writerow([layer,tag,*data.shape,n,p,hashlib.sha256(minor.tobytes()).hexdigest(),digest])
            out.flush()


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.stdout)
