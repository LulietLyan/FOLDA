"""M4 experiments for static reparameterization. No shape-specific dispatch."""
import ctypes as ct
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
import sys
from time import perf_counter_ns as clock

import torch

from conditioning import Pair, match, pack, rms_bound, select


@dataclass(frozen=True)
class Case:
    rows: int
    width: int
    hidden: int
    outputs: int
    style: str
    split: int = 0
    delta: float = 1.e-4


CASES = {
    "previous": Case(32, 2, 512, 8, "previous"),
    "aligned": Case(96, 8, 2048, 16, "aligned"),
    "plain": Case(96, 8, 2048, 16, "plain"),
    "scaled": Case(81, 2, 1537, 13, "scaled"),
    "two_inputs": Case(65, 8, 1536, 11, "aligned", 4),
    "shifted": Case(64, 8, 1536, 11, "perturbed", 4),
    "triple": Case(64, 3, 1024, 16, "triple"),
    "wide": Case(128, 64, 2048, 64, "aligned"),
    "ordinary": Case(256, 1024, 4096, 64, "plain"),
    "thin": Case(128, 384, 128, 64, "plain"),
}
MODES = dict(before=0, after=1, qr=2, gram=3, static64=3, paired32=3, unit=3, paired=3, double=4)


def elapsed(function):
    begin = clock()
    result = function()
    return clock() - begin, result


def generate(case, seed, requests):
    torch.manual_seed(seed)
    width, hidden = case.width, case.hidden
    source = torch.randn(case.rows, width)
    basis = torch.randn(width, hidden) / math.sqrt(width)
    reader = torch.randn(hidden, case.outputs) / math.sqrt(hidden)
    batch = [source] + [torch.randn_like(source) for index in range(requests - 1)]
    if case.style == "previous":
        basis[1] = basis[0] + case.delta * basis[1]
        for index, values in enumerate(batch):
            values[:, 0] = 1. if index == 0 else 2.**((index % 5) - 2)
            values[:, 1] = -values[:, 0]
    elif case.style == "triple":
        basis[2] = basis[0] + basis[1] + case.delta * basis[2]
        for values in batch:
            values[:, :2] = 1.
            values[:, 2] = -1.
    elif case.style in ("aligned", "perturbed", "scaled"):
        half = width // 2
        for index in range(half):
            parent = index if case.split else index * 2
            child = index + half if case.split else parent + 1
            scale = 1.375 if case.style == "scaled" else (-1.)**index * 2.**(index % 3 - 1)
            basis[child] = scale * basis[parent] + case.delta * basis[child]
            for values in batch:
                values[:, child] = torch.sign(values[:, child]) * (2.**torch.randint(-1, 2, (case.rows,)))
                values[:, parent] = -scale * values[:, child]
                if case.style == "perturbed":
                    values[:, parent] += 0.01 * torch.randn(case.rows)
    elif case.style != "plain":
        raise ValueError(case.style)
    split = case.split or width
    return basis, reader, [(values[:, :split].contiguous(), values[:, split:].contiguous()) for values in batch]


def original(basis, reader, requests, double):
    if double:
        basis, reader = basis.double(), reader.double()
    answers = []
    for left, right in requests:
        first = left.size(1)
        hidden = left.to(basis.dtype) @ basis[:first]
        if right.numel():
            hidden = hidden + right.to(basis.dtype) @ basis[first:]
        answers.append((hidden * torch.rsqrt(hidden.square().mean(1, True) + 1.e-6)) @ reader)
    return torch.stack(answers)


def weights(basis, reader, method):
    if method in ("before", "after"):
        return basis, reader, ()
    if method == "double":
        matrix = basis.double()
        return torch.cat((matrix @ reader.double(), matrix @ matrix.T), dim=1), reader, ()
    if method == "qr":
        orthogonal, triangular = torch.linalg.qr(basis.double().T, mode="reduced")
        return triangular.T.float().contiguous(), (orthogonal.T @ reader.double()).float().contiguous(), ()
    if method in ("chol", "mixed"):
        rows = basis.double()
        lower = torch.linalg.cholesky(rows @ rows.T)
        readout = torch.linalg.solve_triangular(lower, rows @ reader.double(), upper=False)
        return (lower if method == "mixed" else lower.float()).contiguous(), readout.float().contiguous(), ()
    if method in ("root", "spectral"):
        rows = basis.double()
        gram = rows @ rows.T
        if method == "root":
            factor = torch.linalg.cholesky(gram)
        else:
            values, vectors = torch.linalg.eigh(gram)
            if bool((values < 0).any()):
                raise ArithmeticError("Gram matrix has a negative eigenvalue")
            factor = vectors * values.sqrt()
        return torch.cat((rows @ reader.double(), factor), dim=1).float().contiguous(), reader, ()
    pairs = match(basis) if method in ("unit", "paired", "paired32", "unfused") else ()
    if method == "unit":
        pairs = tuple(Pair(edge.anchor, edge.detail, math.copysign(1., edge.coefficient)) for edge in pairs)
    return pack(basis, reader, pairs, double_setup=method not in ("gram", "paired32")), reader, pairs


class Link(ct.Structure):
    _fields_ = [("anchor", ct.c_int), ("detail", ct.c_int), ("coefficient", ct.c_float)]


class Call(ct.Structure):
    _fields_ = [(name, ct.c_int) for name in ("mode", "rows", "width", "hidden", "outputs", "split", "rank", "count")]
    _fields_ += [(name, ct.c_void_p) for name in ("pairs", "input", "other", "weights", "reader", "out",
                                              "work", "scratch", "extra", "precise", "wide_input", "wide_output")]


def buffers(case, requests):
    rows, width, hidden, outputs = case.rows, case.width, case.hidden, case.outputs
    guards = []

    def allocate(size, dtype=torch.float32):
        block = torch.full((size + 32,), math.nan, dtype=dtype)
        guards.append(block[-32:])
        return block[:-32]

    workspace = (allocate(rows * max(hidden, width + outputs)), allocate(rows * width),
                 allocate(rows * hidden if case.split else 1), allocate(rows * width, torch.float64),
                 allocate(rows * (width + outputs), torch.float64))
    out = allocate(len(requests) * rows * outputs).view(len(requests), rows, outputs)
    return out, workspace, guards


def build(case, method, requests, params, out, workspace):
    matrix, reader, pairs = params
    links = (Link * len(pairs))(*(Link(pair.anchor, pair.detail, pair.coefficient) for pair in pairs))
    work, scratch, extra, wide, values = (block.data_ptr() for block in workspace)
    calls = (Call * len(requests))()
    for index, (source, other) in enumerate(requests):
        calls[index] = Call(MODES[method], case.rows, case.width, case.hidden, case.outputs,
                            source.size(1), matrix.size(1), len(pairs), ct.addressof(links),
                            source.data_ptr(), other.data_ptr(), matrix.data_ptr(), reader.data_ptr(),
                            out[index].data_ptr(), work, scratch, extra, matrix.data_ptr(), wide, values)
    calls.refs = params, links, requests, out, workspace
    return calls


def check(result, exact, baseline):
    assert result.dtype == torch.float32 and result.shape == baseline.shape == exact.shape
    finite = bool(torch.isfinite(result).all())
    errors = [float((result.double() - value.double()).abs().max()) if finite else None
              for value in (exact, baseline)]
    return dict(errors=errors, valid=finite and max(errors) < 1.e-4)


def report_bound(bound):
    return dict(status=bound.status, accepted=bound.passes, margin=float(bound.margin),
                error=float(bound.error) if bound.error is not None else None)


def experiment(lib, case, seed, requests, rounds, generator=generate):
    basis, reader, data = generator(case, seed, requests)
    baseline = original(basis, reader, data, False)
    exact = original(basis, reader, data, True)
    out, workspace, guards = buffers(case, data)
    search, (choice, tried) = elapsed(lambda: select(basis, reader, immutable=True, allow_reassociation=True))
    records, functions = {}, {}
    randomizer = random.Random(seed)
    order = list(MODES)
    randomizer.shuffle(order)
    for method in order:
        setup, params = elapsed(lambda: weights(basis, reader, method))
        matrix, _, pairs = params
        binding, calls = elapsed(lambda: build(case, method, data, params, out, workspace))
        functions[method] = calls
        out.fill_(math.nan)
        first, _ = elapsed(lambda: lib.run(calls, requests))
        before = out.clone()
        out.fill_(math.nan)
        lib.run(calls, requests)
        record = dict(**check(before, exact, baseline), setup_ns=setup, bind_ns=binding, first_ns=first,
                      pairs=len(pairs), ns=[], repeat_equal=torch.equal(before.view(torch.int32), out.view(torch.int32)))
        if method == "paired":
            record["transform"] = [asdict(pair) for pair in pairs]
            if case.width <= 16:
                record["bound"] = report_bound(rms_bound(basis, reader, matrix, pairs))
        records[method] = record
    for method, matrix, pairs, bound in tried:
        assert torch.equal(functions[method].refs[0][0], matrix)
        assert functions[method].refs[0][2] == pairs
        records[method]["bound"] = report_bound(bound)
    history = []
    for repeat in range(rounds):
        randomizer.shuffle(order)
        history.append(order.copy())
        for method in order:
            calls = functions[method]
            duration, _ = elapsed(lambda: lib.run(calls, requests))
            records[method]["ns"].append(duration)
    for method, calls in functions.items():
        out.fill_(math.nan)
        lib.run(calls, requests)
        assert check(out, exact, baseline) == {key: records[method][key] for key in ("valid", "errors")}
        assert records[method]["repeat_equal"] and all(bool(guard.isnan().all()) for guard in guards)
    return dict(case=asdict(case), seed=seed, requests=requests, choice=choice, search_ns=search, methods=records,
                original=check(baseline, exact, baseline), reference_gap=float((baseline.double() - exact).abs().max()),
                order=history)


def main(seed):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    lib = ct.CDLL(str(Path("kernel.so").resolve()))
    lib.run.argtypes = [ct.POINTER(Call), ct.c_int]
    lib.run.restype = None
    assert lib.single_thread()
    print(torch.__version__, seed, flush=True)
    if seed == 0:
        with open("replay.jsonl", "x") as output:
            for original_seed in range(2000, 2128):
                result = experiment(lib, CASES["previous"], original_seed, 1, 0)
                print(json.dumps(result, allow_nan=False), file=output)
        return
    for name, case in CASES.items():
        result = experiment(lib, case, seed, 8, 13)
        with Path("raw", f"{name}-{seed}.json").open("x") as output:
            json.dump(result, output, allow_nan=False, indent=1)
        print(name, result["choice"], [key for key, row in result["methods"].items() if not row["valid"]], flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]))
