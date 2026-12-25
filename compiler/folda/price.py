"""Price rewritten linear maps with the same physical contract.

A graph rewrite may reduce the width of a frozen multiply, fuse an
epilogue, or keep the original map.  Scalar readouts remain two GEMM
maps that share the intermediate tensor.  Equal-width heads form one
dataflow: a packed multiply writes Z, then a block decoder restores the
consumer heads.  The graph arena keeps a private A panel per worker, so
axis 5 packs A once for every worker.  The cheaper schedule and the
cheaper of the full map and the reduced map plus restoration are chosen
by the same price that the runtime executes.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

from .gemm_plan import (GemmEstimate, GemmKernel, GemmPlan, GemmRates, GemmShape,
                        apple_m4_kernel, apple_m4_rates, price_shape)


@dataclass(frozen=True)
class LinearPrice:
    kind: str
    compute_plan: GemmPlan
    compute: GemmEstimate
    restore_plan: GemmPlan | None
    restore: GemmEstimate | None
    prepare_ns: float
    forward_ns: float
    total_ns: float
    schedule: tuple[int, int, int, int] | None = None


def _require_shape(m: int, n: int, k: int) -> GemmShape:
    return GemmShape(m, n, k)


def _rates(rates: GemmRates | None) -> GemmRates:
    return rates if rates is not None else apple_m4_rates()


def _kernel(kernel: GemmKernel | None) -> GemmKernel:
    return kernel if kernel is not None else apple_m4_kernel()


def _bandwidth(rates: GemmRates | None) -> float:
    value = _rates(rates).memory_bandwidth_bytes_per_ns
    if value <= 0:
        raise ValueError("restoration needs a positive memory bandwidth")
    return value


def _resident(nbytes: int, rates: GemmRates | None, composed: bool = True) -> bool:
    if not composed:
        return False
    cache = _rates(rates).cache_bytes
    return cache > 0 and nbytes <= cache


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _live_issued_flops(m: int, n: int, k: int) -> int:
    issued = 0
    row = 0
    while row + 4 <= m:
        cols8, rem = divmod(n, 8)
        cols4, cols1 = divmod(rem, 4)
        issued += 2 * 4 * 8 * cols8 * k
        issued += 2 * 4 * 4 * cols4 * k
        issued += 2 * 4 * cols1 * k
        row += 4
    rows = m - row
    if rows:
        cols4, cols1 = divmod(n, 4)
        issued += 2 * rows * 4 * cols4 * k
        issued += 2 * rows * cols1 * k
    return issued


def _live_peak(m: int, n: int, base: float) -> float:
    width = 8 if n >= 8 else (4 if n >= 4 else 1)
    rows = 4 if m >= 4 else m
    return base * (rows / 4.0) * (width / 8.0)


def _sme_issued_flops(m: int, n: int, k: int, tile: int, lanes: int) -> int:
    issued = 0
    for i in range(0, m, tile):
        rows = min(tile, m - i)
        rg = 1 if rows <= lanes else 2
        for j in range(0, n, tile):
            cols = min(tile, n - j)
            cg = 1 if cols <= lanes else 2
            issued += 2 * rg * cg * lanes * lanes * k
    return issued


def _peak_flops_per_ns(rate_ns_per_flop: float, fallback: float) -> float:
    """GemmRates store nanoseconds per flop. The roof divides by flops per ns."""
    if rate_ns_per_flop > 0:
        return 1.0 / rate_ns_per_flop
    return fallback


def _graph_schedules(m: int, n: int, k: int, workers: int, *,
                     sme: bool, tile: int, item_bytes: int = 4
                     ) -> tuple[tuple[int, int, int, int], ...]:
    mr, nr = _ceil_div(m, tile), _ceil_div(n, tile)
    budget = max(1, min(workers, 64, max(1, mr * nr)))
    found = []
    if item_bytes == 2:
        # The FP16 bank executes packed GEMV, SME row panels and SME
        # B-stationary panels. Other FP32 members are not in this runtime.
        if m == 1:
            gemv_budget = min(budget, nr)
            for p in range(1, gemv_budget + 1):
                found.append((p, 0, 6, 0))
        if sme:
            for p in range(1, budget + 1):
                if p <= mr:
                    found.append((p, p, 2, 0))
                if p <= nr:
                    found.append((p, p, 5, 0))
        elif m != 1:
            found.append((1, 0, 2, 0))
        return tuple(found)
    if m == 1 or n == 1:
        gemv_budget = min(budget, nr if m == 1 else mr)
        for p in range(1, gemv_budget + 1):
            found.append((p, 0, 6, 0))
    if n > 1:
        found.append((1, 0, 7, 0))
    for p in range(1, budget + 1):
        if sme:
            if p <= mr:
                found.append((p, p, 2, 0))
            if p <= nr:
                found.append((p, p, 5, 0))
        if p <= mr:
            found.append((p, 0, 2, 0))
        if p <= nr:
            found.append((p, 0, 5, 0))
        if not sme:
            found.append((p, 0, 0 if p == 1 else 3, 0))
    return tuple(found)


def _pack_a_bytes(m: int, n: int, k: int, tile: int, axis: int,
                  item_bytes: int = 4) -> int:
    if axis == 7:
        return 0
    if axis == 6 and m == 1:
        # FP16 GEMV reads the caller row directly. FP32 packs a compact K vector.
        return 0 if item_bytes == 2 else k * 4
    row_panels = _ceil_div(m, tile)
    panel = tile * k * item_bytes
    if axis == 5:
        # Each worker keeps one private A panel and rebuilds every row
        # panel when it advances to the next owned N panel.
        return row_panels * _ceil_div(n, tile) * panel
    return row_panels * panel


def _multiply_ns(m: int, n: int, k: int, schedule: tuple[int, int, int, int], *,
                 rates: GemmRates, sme: bool, tile: int, lanes: int,
                 resident_c: bool, item_bytes: int = 4) -> float:
    workers, matrix, axis, _ = schedule
    sme_path = bool(matrix) and sme and lanes > 0
    mt, nt = _ceil_div(m, tile), _ceil_div(n, tile)
    tiles = mt * nt
    # Both banks accumulate the multiply in FP32. Operand traffic follows the
    # stored element size.
    output = m * n * 4
    if axis == 6:
        issued = 2 * m * n * k
    elif axis == 7:
        issued = _live_issued_flops(m, n, k)
    elif sme_path:
        issued = _sme_issued_flops(m, n, k, tile, lanes)
    else:
        issued = 2 * mt * tile * nt * tile * k
    unique = ((k * item_bytes if axis == 6 and m == 1 else m * k * item_bytes) +
              n * k * item_bytes + (0 if resident_c else output))
    if axis == 7:
        peak = _live_peak(m, n, _peak_flops_per_ns(rates.live_flop_ns, 80.0))
    elif axis == 6:
        peak = _peak_flops_per_ns(rates.gemv_flop_ns, 80.0)
    elif sme_path:
        peak = 1.0 / rates.flop_ns if rates.flop_ns else 2500.0
    else:
        peak = 1.0 / rates.neon_flop_ns if rates.neon_flop_ns else 600.0
    fit = 1.0 / (1.0 + (unique / rates.working_set_half_bytes) **
                 rates.working_set_alpha)
    sat = (rates.dram_saturation_workers +
           (rates.core_saturation_workers - rates.dram_saturation_workers) * fit)
    raw_workers = workers / (1.0 + rates.worker_coordination * max(0, workers - 1))
    sat_workers = sat / (1.0 + rates.worker_coordination * max(0.0, sat - 1.0))
    compute_workers = min(raw_workers, sat_workers)
    cache = rates.cache_bytes or (512 * 1024)
    full_panel = tile * k * item_bytes
    intra = max(0.0, (full_panel - cache) / cache)
    inter = max(0.0, (full_panel - cache) / max(cache, full_panel))
    visits = 1
    if axis == 2:
        visits = mt
    elif axis == 5:
        visits = nt
    elif axis == 3:
        visits = mt * nt
    reuse = (1.0 + rates.cache_overflow_stall * intra +
             rates.reuse_visit_stall * inter * sqrt(max(0, visits - 1)))
    compute = issued / (peak * compute_workers) * reuse
    memory_workers = min(sat, 1.0 + 0.8 * max(0, workers - 1))
    bandwidth = rates.memory_bandwidth_bytes_per_ns or 120.0
    memory = unique / (bandwidth * memory_workers)
    launch = 420.0 + (180.0 + rates.team_wake_ns) * max(0, workers - 1) + (
        tiles * 14.0 / max(1, workers))
    streaming = 80.0 * workers if sme_path and axis not in (6, 7) else 0.0
    pack = _pack_a_bytes(m, n, k, tile, axis, item_bytes) * rates.pack_a_ns_per_byte
    chain = 0.0
    if axis == 6:
        panels = nt if m == 1 else mt
        waves = _ceil_div(panels, workers)
        tau = rates.gemv_m1_chain_ns if m == 1 else rates.gemv_n1_chain_ns
        chain = waves * k * tau
    roof = max(compute, memory, chain)
    contention = rates.team_contention * roof * max(0.0, workers - sat)
    return roof + launch + streaming + contention + pack


def _decode_ns(m: int, d: int, width: int, consumers: int, terms: int,
               schedule: tuple[int, int, int, int], *,
               rates: GemmRates, resident: bool, item_bytes: int = 4) -> float:
    workers, _, axis, _ = schedule
    identity = width == consumers and terms == 0
    issued = m * consumers * d if identity else 2 * m * d * terms
    peak = (1.0 / rates.neon_flop_ns) if rates.neon_flop_ns else 600.0
    decode_workers = workers if axis == 2 else 1
    mid = m * width * d * 4
    delivered = m * consumers * d * item_bytes
    traffic = delivered + (0 if resident else mid)
    return issued / (peak * decode_workers) + traffic / _bandwidth(rates)


def _price_pair(compute_shape: GemmShape, restore_shape: GemmShape | None,
                calls: int, *,
                kernel: GemmKernel | None,
                rates: GemmRates | None,
                memory_limit: int | None,
                worker_budget: int | None,
                resident_mid: bool
                ) -> tuple[GemmPlan, GemmEstimate, GemmPlan | None, GemmEstimate | None]:
    compute_plan, compute = price_shape(
        compute_shape, calls, kernel=kernel, rates=rates,
        memory_limit=memory_limit, worker_budget=worker_budget,
        resident_c=resident_mid)
    if restore_shape is None:
        return compute_plan, compute, None, None
    restore_plan, restore = price_shape(
        restore_shape, calls, kernel=kernel, rates=rates,
        memory_limit=memory_limit, worker_budget=worker_budget,
        resident_a=resident_mid)
    return compute_plan, compute, restore_plan, restore


def price_linear(m: int, n: int, k: int, calls: int = 1, *,
                 kernel: GemmKernel | None = None,
                 rates: GemmRates | None = None,
                 memory_limit: int | None = None,
                 worker_budget: int | None = None) -> LinearPrice:
    """Price one dense multiply left by the rewritten graph."""
    plan, estimate = price_shape(_require_shape(m, n, k), calls,
                                 kernel=kernel, rates=rates,
                                 memory_limit=memory_limit,
                                 worker_budget=worker_budget)
    return LinearPrice("linear", plan, estimate, None, None,
                       estimate.prepare_ns, estimate.forward_ns,
                       estimate.total_ns)


def price_readout(m: int, k: int, rank: int, consumers: int, calls: int = 1, *,
                  kernel: GemmKernel | None = None,
                  rates: GemmRates | None = None,
                  memory_limit: int | None = None,
                  worker_budget: int | None = None,
                  composed: bool = True) -> LinearPrice:
    """Price independent readouts and the restoration of all consumers."""
    if type(rank) is not int or type(consumers) is not int:
        raise ValueError("rank and consumers must be integers")
    if not 1 <= rank <= consumers:
        raise ValueError("rank must lie between 1 and the consumer count")
    compute_shape = _require_shape(m, rank, k)
    if rank == consumers:
        plan, estimate = price_shape(compute_shape, calls, kernel=kernel,
                                     rates=rates, memory_limit=memory_limit,
                                     worker_budget=worker_budget)
        return LinearPrice("direct", plan, estimate, None, None,
                           estimate.prepare_ns, estimate.forward_ns,
                           estimate.total_ns)
    restore_shape = _require_shape(m, consumers, rank)
    resident = _resident(m * rank * compute_shape.item_bytes, rates, composed)
    compute_plan, compute, restore_plan, restore = _price_pair(
        compute_shape, restore_shape, calls, kernel=kernel, rates=rates,
        memory_limit=memory_limit, worker_budget=worker_budget,
        resident_mid=resident)
    prepare = compute.prepare_ns + restore.prepare_ns
    forward = compute.forward_ns + restore.forward_ns
    return LinearPrice("reduced", compute_plan, compute, restore_plan, restore,
                       prepare, forward, prepare + calls * forward)


def choose_readout(m: int, k: int, rank: int, consumers: int, calls: int = 1, *,
                   kernel: GemmKernel | None = None,
                   rates: GemmRates | None = None,
                   memory_limit: int | None = None,
                   worker_budget: int | None = None,
                   composed: bool = True) -> LinearPrice:
    """Keep the full consumer map or the reduced readout, whichever is cheaper."""
    full = price_linear(m, consumers, k, calls, kernel=kernel, rates=rates,
                        memory_limit=memory_limit, worker_budget=worker_budget)
    if rank == consumers:
        return full
    reduced = price_readout(m, k, rank, consumers, calls, kernel=kernel,
                            rates=rates, memory_limit=memory_limit,
                            worker_budget=worker_budget, composed=composed)
    if reduced.total_ns < full.total_ns:
        return reduced
    return full


def choose_head_schedule(m: int, k: int, d: int, width: int, consumers: int,
                         terms: int = 0, workers: int = 10, *,
                         kernel: GemmKernel | None = None,
                         rates: GemmRates | None = None,
                         composed: bool = True,
                         sme: bool | None = None,
                         tile: int | None = None,
                         item_bytes: int = 4
                         ) -> tuple[int, int, int, int]:
    """Return the graph schedule with the lowest T(G, p)."""
    return price_heads(m, k, d, width, consumers, terms, 1, kernel=kernel,
                       rates=rates, worker_budget=workers, composed=composed,
                       sme=sme, tile=tile, item_bytes=item_bytes).schedule


def price_heads(m: int, k: int, d: int, width: int, consumers: int,
                terms: int = 0, calls: int = 1, *,
                kernel: GemmKernel | None = None,
                rates: GemmRates | None = None,
                memory_limit: int | None = None,
                worker_budget: int | None = None,
                composed: bool = True,
                sme: bool | None = None,
                tile: int | None = None,
                item_bytes: int = 4) -> LinearPrice:
    """Price one frozen head group as a multiply followed by a block decode."""
    if min(m, k, d, width, consumers) <= 0 or width > consumers or terms < 0:
        raise ValueError("invalid head group")
    if item_bytes not in (2, 4):
        raise ValueError("head pricing stores FP16 or FP32 operands")
    kernel = _kernel(kernel)
    rates = _rates(rates)
    sme = kernel.isa == "sme" if sme is None else sme
    tile = kernel.mr if tile is None else tile
    lanes = kernel.svl_fp32 if sme else 0
    budget = 10 if worker_budget is None else worker_budget
    compute_shape = GemmShape(m, width * d, k, item_bytes)
    # The multiply writes an FP32 panel on both the FP32 and FP16 banks.
    mid_bytes = m * width * d * 4
    resident = _resident(mid_bytes, rates, composed)
    compute_plan, compute = price_shape(
        compute_shape, calls, kernel=kernel, rates=rates,
        memory_limit=memory_limit, worker_budget=worker_budget,
        resident_c=resident)
    best = None
    for schedule in _graph_schedules(m, width * d, k, budget, sme=sme, tile=tile,
                                     item_bytes=item_bytes):
        multiply = _multiply_ns(m, width * d, k, schedule, rates=rates, sme=sme,
                                tile=tile, lanes=lanes, resident_c=resident,
                                item_bytes=item_bytes)
        decode = _decode_ns(m, d, width, consumers, terms, schedule,
                            rates=rates, resident=resident, item_bytes=item_bytes)
        forward = multiply + decode
        key = (forward, schedule[0], schedule[2], schedule[1])
        if best is None or key < best[0]:
            best = (key, schedule, forward)
    _, schedule, forward = best
    kind = "heads" if width == consumers and terms == 0 else "reduced"
    return LinearPrice(kind, compute_plan, compute, None, None,
                       compute.prepare_ns, forward,
                       compute.prepare_ns + calls * forward, schedule)


def gemm_model(*, tile: int = 32, workers: int = 10, composed: bool = True,
               calls: int = 1) -> dict:
    """Graph-cover prices taken from the GEMM selector."""
    if (type(tile) is not int or tile < 1 or type(workers) is not int or workers < 1
            or type(composed) is not bool or type(calls) is not int or calls < 1):
        raise ValueError("invalid GEMM graph model")
    return {"gemm": True, "tile": tile, "workers": workers,
            "composed": composed, "calls": calls}
