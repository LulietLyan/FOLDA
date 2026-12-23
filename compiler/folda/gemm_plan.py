"""A dense-GEMM backend candidate provider for FOLDA's graph solver.

This module is deliberately independent of Torch and of a particular Arm
instruction set.  It prices the physical FOLDA execution contract: packed
panel bytes, issued tile work, arithmetic intensity, a roofline bound, SME ZA
topology, and the GEMV member of the same candidate set.  Rates are calibration
inputs.  After a graph rewrite, every remaining dense multiply is priced by
this same contract.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil, exp, isfinite, log


def ceil_div(a: int, b: int) -> int:
    if type(a) is not int or type(b) is not int or a < 0 or b <= 0:
        raise ValueError("invalid division")
    return (a + b - 1) // b


@dataclass(frozen=True)
class GemmShape:
    m: int
    n: int
    k: int
    item_bytes: int = 4

    def __post_init__(self):
        if (type(self.m) is not int or type(self.n) is not int or
                type(self.k) is not int or min(self.m, self.n, self.k) <= 0):
            raise ValueError("invalid GEMM shape")
        if type(self.item_bytes) is not int or self.item_bytes not in (1, 2, 4, 8):
            raise ValueError("invalid item size")


@dataclass(frozen=True)
class GemmKernel:
    """A candidate kernel contract.

    ``mr`` and ``nr`` describe the useful microkernel tile.  ``mc``, ``nc``
    and ``kc`` describe the macro tiles used by its packing path.
    """

    name: str
    mr: int
    nr: int
    mc: int
    nc: int
    kc: int
    small_m: bool = False
    supports_prepacked_b: bool = False
    # External kernels must opt out explicitly.  FOLDA candidates opt in so a
    # library name cannot silently enter the primary plan set.
    self_hosted: bool = False
    isa: str = "neon"
    svl_fp32: int = 0
    za_tiles: int = 0
    supports_predicated_tail: bool = False
    supports_gemv: bool = False

    def __post_init__(self):
        if not self.name or min(self.mr, self.nr, self.mc, self.nc, self.kc) <= 0:
            raise ValueError("invalid kernel contract")
        if self.mc < self.mr or self.nc < self.nr:
            raise ValueError("macro tile is smaller than micro tile")
        if self.isa not in ("neon", "sme", "gemv"):
            raise ValueError("invalid Arm kernel ISA")
        if type(self.svl_fp32) is not int or type(self.za_tiles) is not int:
            raise ValueError("invalid SME capability")
        if self.isa == "sme" and (self.svl_fp32 <= 0 or self.za_tiles <= 0):
            raise ValueError("SME kernels must declare SVL and ZA tiles")
        if self.isa != "sme" and (self.svl_fp32 or self.za_tiles):
            raise ValueError("only SME kernels declare SVL and ZA tiles")


@dataclass(frozen=True)
class GemmRates:
    """Calibrated rates in nanoseconds per unit."""

    pack_a_ns_per_byte: float = 0.0
    pack_b_ns_per_byte: float = 0.0
    flop_ns: float = 0.0
    allocation_ns: float = 0.0
    worker_sync_ns: float = 0.0
    team_wake_ns: float = 0.0
    dispatch_ns: float = 0.0
    sme_enter_ns: float = 0.0
    sme_exit_ns: float = 0.0
    # Physical prices used by the unified roofline estimator.  Zero keeps
    # compatibility with legacy additive calibrations and disables that term.
    memory_bandwidth_bytes_per_ns: float = 0.0
    issue_ns_per_tile: float = 0.0
    latency_floor_ns: float = 0.0
    parallel_efficiency: float = 1.0
    worker_coordination: float = 0.10
    gemv_flop_ns: float = 0.0
    cache_bytes: int = 0
    k_block_ns_per_tile: float = 0.0
    working_set_half_bytes: float = 450 * 1024 * 1024
    working_set_alpha: float = 3.5
    dram_saturation_workers: float = 3.75
    core_saturation_workers: float = 8.0
    team_contention: float = 0.20
    cache_overflow_stall: float = 0.0
    reuse_visit_stall: float = 0.005
    gemv_m1_chain_ns: float = 0.15
    gemv_n1_chain_ns: float = 4.0
    neon_flop_ns: float = 0.0
    live_flop_ns: float = 0.0

    def __post_init__(self):
        values = (self.pack_a_ns_per_byte, self.pack_b_ns_per_byte,
                  self.flop_ns, self.allocation_ns, self.worker_sync_ns,
                  self.team_wake_ns, self.dispatch_ns, self.sme_enter_ns,
                  self.sme_exit_ns,
                  self.memory_bandwidth_bytes_per_ns, self.issue_ns_per_tile,
                  self.latency_floor_ns, self.parallel_efficiency,
                  self.worker_coordination,
                  self.gemv_flop_ns, self.k_block_ns_per_tile,
                  self.working_set_half_bytes, self.working_set_alpha,
                  self.dram_saturation_workers, self.core_saturation_workers,
                  self.team_contention, self.cache_overflow_stall,
                  self.reuse_visit_stall, self.gemv_m1_chain_ns,
                  self.gemv_n1_chain_ns)
        if any(not isfinite(x) or x < 0 for x in values):
            raise ValueError("invalid GEMM rates")
        if not 0 < self.parallel_efficiency <= 1:
            raise ValueError("parallel efficiency must be in (0, 1]")
        if self.worker_coordination < 0:
            raise ValueError("worker coordination must be non-negative")
        if self.working_set_half_bytes <= 0 or self.working_set_alpha <= 0:
            raise ValueError("working-set saturation prior must be positive")
        if self.dram_saturation_workers <= 0 or self.core_saturation_workers <= 0:
            raise ValueError("saturation workers must be positive")
        if self.core_saturation_workers < self.dram_saturation_workers:
            raise ValueError("core saturation cannot sit below the DRAM floor")
        if type(self.cache_bytes) is not int or self.cache_bytes < 0:
            raise ValueError("invalid cache size")


@dataclass(frozen=True)
class GemmPlan:
    """One legal macro schedule.

    ``loop`` is either the ordinary ``ic_pc_jc`` schedule or the
    ``pc_jc_ic`` schedule that shares a packed B panel across M blocks.
    ``pack_a_per_n`` represents the current MpGEMM dispatch behavior where
    each output tile packs A independently.
    ``k_block`` is a private reduction block. Zero keeps the kernel's default
    full-K schedule.
    """

    kernel: str
    loop: str
    workers: int
    pack_a_per_n: bool
    prepack_b: bool
    persistent_b: bool = False
    tail_policy: str = "padded"
    k_block: int = 0

    def __post_init__(self):
        if self.loop not in ("ic_pc_jc", "pc_jc_ic", "gemv", "live"):
            raise ValueError("invalid loop order")
        if type(self.workers) is not int or self.workers <= 0:
            raise ValueError("invalid worker count")
        if self.loop == "gemv" and (self.pack_a_per_n or not self.prepack_b):
            raise ValueError("GEMV is a prepacked-B plan")
        if self.loop == "live" and (self.pack_a_per_n or self.prepack_b or
                                    self.persistent_b or self.k_block):
            raise ValueError("live layout does not pack panels")
        if type(self.k_block) is not int or self.k_block < 0:
            raise ValueError("invalid K block")
        if self.loop == "gemv" and self.k_block:
            raise ValueError("GEMV does not use K blocking")
        if self.loop == "pc_jc_ic" and self.pack_a_per_n:
            raise ValueError("shared-B loop cannot pack A per N tile")
        if self.persistent_b and not self.prepack_b:
            raise ValueError("persistent B requires prepacking")
        if self.tail_policy not in ("padded", "predicated"):
            raise ValueError("invalid tail policy")


@dataclass(frozen=True)
class GemmEstimate:
    prepare_ns: float
    forward_ns: float
    total_ns: float
    pack_a_bytes: int
    pack_b_bytes: int
    useful_flops: int
    executed_flops: int
    workers: int
    a_pack_events: int
    b_pack_events: int
    dispatch_events: int
    streaming_events: int = 0
    za_bytes: int = 0
    za_tile_events: int = 0
    issued_flops: int = 0
    stream_bytes: int = 0
    arithmetic_intensity: float = 0.0
    compute_roof_ns: float = 0.0
    bandwidth_roof_ns: float = 0.0
    latency_floor_ns: float = 0.0
    tile_events: int = 0
    kernel_path: str = "gemm"
    k_block: int = 0

    @property
    def waste_ratio(self) -> float:
        return self.executed_flops / self.useful_flops


def _positive_calls(calls: int) -> int:
    if type(calls) is not int or calls <= 0:
        raise ValueError("calls must be a positive integer")
    return calls


def active_za_tile_events(shape: GemmShape, kernel: GemmKernel,
                          tail_policy: str) -> int:
    """Count the active ZA accumulators in FOLDA's rectangular tile stream.

    A full ``2L x 2L`` tile uses four ZA accumulators.  A rectangular edge
    uses only the row and column groups that contain valid values.  This is a
    property of one FOLDA outer-product dataflow, rather than a choice among
    external libraries.  The count is used for calibration and for checking
    that the cost model prices the same tail behavior as ``folda_outer_rect``.
    """
    if kernel.isa != "sme":
        return 0
    if tail_policy not in ("padded", "predicated"):
        raise ValueError("invalid tail policy")
    if kernel.svl_fp32 <= 0:
        raise ValueError("SME kernel needs a positive SVL")
    rows_per_tile = kernel.mr
    cols_per_tile = kernel.nr
    total = 0
    for row0 in range(0, shape.m, rows_per_tile):
        rows = min(rows_per_tile, shape.m - row0)
        for col0 in range(0, shape.n, cols_per_tile):
            cols = min(cols_per_tile, shape.n - col0)
            if tail_policy == "padded":
                total += kernel.za_tiles
            else:
                row_groups = 1 if rows <= kernel.svl_fp32 else 2
                col_groups = 1 if cols <= kernel.svl_fp32 else 2
                total += row_groups * col_groups
    return total


def _live_issued_flops(shape: GemmShape) -> int:
    """Count the live 4x8 / 4x4 / scalar microkernel stream."""
    issued = 0
    row = 0
    while row + 4 <= shape.m:
        cols8, rem = divmod(shape.n, 8)
        cols4, cols1 = divmod(rem, 4)
        issued += 2 * 4 * 8 * cols8 * shape.k
        issued += 2 * 4 * 4 * cols4 * shape.k
        issued += 2 * 4 * cols1 * shape.k
        row += 4
    rows = shape.m - row
    if rows:
        cols4, cols1 = divmod(shape.n, 4)
        issued += 2 * rows * 4 * cols4 * shape.k
        issued += 2 * rows * cols1 * shape.k
    return issued


def _live_vector_scale(m: int, n: int) -> float:
    width = 8 if n >= 8 else (4 if n >= 4 else 1)
    rows = 4 if m >= 4 else m
    return (rows / 4.0) * (width / 8.0)


def _issued_flops(shape: GemmShape, kernel: GemmKernel, plan: GemmPlan) -> int:
    """Price instructions issued by the tile stream, including masked tails.

    A predicated SME edge still enters the streaming mode and issues one ZA
    outer product per active SVL group.  Counting useful elements here would
    make M=1 appear 32 times cheaper than the physical path.
    """
    if plan.loop == "live":
        return _live_issued_flops(shape)
    if plan.loop == "gemv" or kernel.isa == "gemv":
        return 2 * shape.m * shape.n * shape.k
    mt = ceil_div(shape.m, kernel.mr)
    nt = ceil_div(shape.n, kernel.nr)
    if plan.tail_policy == "padded" or kernel.isa != "sme":
        return 2 * mt * kernel.mr * nt * kernel.nr * shape.k
    lanes = kernel.svl_fp32
    issued = 0
    for row0 in range(0, shape.m, kernel.mr):
        rows = min(kernel.mr, shape.m - row0)
        rg = 1 if rows <= lanes else 2
        for col0 in range(0, shape.n, kernel.nr):
            cols = min(kernel.nr, shape.n - col0)
            cg = 1 if cols <= lanes else 2
            issued += 2 * rg * cg * lanes * lanes * shape.k
    return issued


def _panel_bytes(shape: GemmShape, kernel: GemmKernel) -> tuple[int, int]:
    """Return physical A and B panel sizes, including zero-filled edges."""
    a = ceil_div(shape.m, kernel.mr) * kernel.mr * shape.k * shape.item_bytes
    b = ceil_div(shape.n, kernel.nr) * kernel.nr * shape.k * shape.item_bytes
    return a, b


def estimate(shape: GemmShape, kernel: GemmKernel, plan: GemmPlan,
             rates: GemmRates, calls: int = 1,
             *, memory_limit: int | None = None,
             resident_a: bool = False, resident_b: bool = False,
             resident_c: bool = False) -> GemmEstimate:
    """Estimate a plan while exposing the sources of its cost.

    Packing and launch terms remain additive. The compute, bandwidth and
    latency roofs are combined by a maximum because they compete for the same
    steady-state interval. Hardware calibration can replace the rates without
    changing the search or accounting identities.

    ``resident_a``, ``resident_b`` and ``resident_c`` mark operands that
    already sit in the calibrated cache. Those bytes leave the compulsory
    DRAM working set, so a producer-consumer chain does not pay the
    intermediate tensor twice.
    """
    calls = _positive_calls(calls)
    if plan.loop == "gemv" and shape.m != 1 and shape.n != 1:
        raise ValueError("GEMV is restricted to a true vector shape")
    if plan.loop == "live" and plan.workers != 1:
        raise ValueError("live layout is the serial direct path")
    if plan.loop == "live" and shape.n == 1:
        raise ValueError("live microkernel vectorizes across N")
    if plan.tail_policy == "predicated" and not (
            kernel.small_m or kernel.supports_predicated_tail):
        raise ValueError("kernel does not provide a predicated tail")
    mt = ceil_div(shape.m, kernel.mc)
    nt = ceil_div(shape.n, kernel.nc)
    k_block = min(shape.k, plan.k_block or kernel.kc)
    kt = ceil_div(shape.k, k_block)
    tiles = mt * nt * kt
    workers = min(plan.workers, max(1, mt * nt))

    # Every packed panel is physically rounded to the kernel width.  This is
    # the cost visible to the SME/NEON stream, including a 32-wide B panel for
    # N=1.
    panel_a, panel_b = _panel_bytes(shape, kernel)
    a_events = mt * kt * (nt if plan.pack_a_per_n else 1)
    b_events = nt * kt if plan.prepack_b else mt * nt * kt
    a_bytes = panel_a * (nt if plan.pack_a_per_n else 1)
    b_bytes = panel_b * (1 if plan.prepack_b else mt)

    useful_flops = 2 * shape.m * shape.n * shape.k
    executed_flops = _issued_flops(shape, kernel, plan)

    if memory_limit is not None:
        if type(memory_limit) is not int or memory_limit < 0:
            raise ValueError("invalid memory limit")
        # One packed B panel and one A panel are the minimum resident buffers.
        resident = (k_block * kernel.nc + kernel.mc * k_block) * shape.item_bytes
        if kernel.isa == "sme" and plan.loop != "gemv":
            resident += (kernel.za_tiles * kernel.svl_fp32 * kernel.svl_fp32 *
                         shape.item_bytes * workers)
        if resident > memory_limit:
            raise ValueError("plan exceeds memory limit")

    if plan.loop == "live":
        a_bytes = 0
        b_bytes = 0
        a_events = 0
        b_events = 0
    pack_a = 0.0 if plan.loop == "live" else a_bytes * rates.pack_a_ns_per_byte
    pack_b = 0.0 if plan.loop == "live" else b_bytes * rates.pack_b_ns_per_byte
    efficiency = rates.parallel_efficiency
    micro_mt = ceil_div(shape.m, kernel.mr)
    micro_nt = ceil_div(shape.n, kernel.nr)
    coordination = 1.0 + rates.worker_coordination * max(0, workers - 1)
    effective_workers = workers * efficiency / coordination
    compute_rate = rates.flop_ns
    if plan.loop == "gemv" and rates.gemv_flop_ns:
        compute_rate = rates.gemv_flop_ns
    elif plan.loop == "live":
        compute_rate = (rates.live_flop_ns or rates.neon_flop_ns or
                        (rates.flop_ns * (2500.0 / 80.0) if rates.flop_ns else 0.0))
        scale = _live_vector_scale(shape.m, shape.n)
        if scale > 0:
            compute_rate /= scale
    compute = executed_flops * compute_rate / effective_workers
    dispatch_events = 0 if workers == 1 else tiles
    dispatch = dispatch_events * rates.dispatch_ns
    sync = (workers - 1) * (rates.worker_sync_ns + rates.team_wake_ns)
    alloc = (2 * workers) * rates.allocation_ns
    streaming_events = (workers if kernel.isa == "sme" and plan.loop not in
                        ("gemv", "live") else 0)
    za_tile_events = (0 if plan.loop == "gemv" else
                      active_za_tile_events(shape, kernel, plan.tail_policy))
    streaming = streaming_events * (rates.sme_enter_ns + rates.sme_exit_ns)
    za_bytes = (kernel.za_tiles * kernel.svl_fp32 * kernel.svl_fp32 *
                shape.item_bytes * workers
                if kernel.isa == "sme" and plan.loop != "gemv" else 0)

    # A panel remains cache-resident only when the complete packed panel fits
    # in the calibrated cache budget.  Otherwise the loop order determines
    # which operand is reread across the other panel dimension.
    out_bytes = shape.m * shape.n * shape.item_bytes
    if plan.loop == "gemv":
        # M=1 keeps a compact K vector. N=1 still reads the packed A panels
        # and the first column of the padded B panel.
        live_a = (shape.k * shape.item_bytes if shape.m == 1 else panel_a)
        stream_bytes = live_a + panel_b + out_bytes
    elif plan.loop == "pc_jc_ic":
        a_stream = (panel_a if rates.cache_bytes and panel_a <= rates.cache_bytes
                    else panel_a * nt)
        b_stream = panel_b if not rates.cache_bytes or panel_b <= rates.cache_bytes else panel_b * mt
        stream_bytes = a_stream + b_stream + out_bytes
    else:
        a_stream = panel_a if not rates.cache_bytes or panel_a <= rates.cache_bytes else panel_a * nt
        b_stream = (panel_b if rates.cache_bytes and panel_b <= rates.cache_bytes
                    else panel_b * mt)
        stream_bytes = a_stream + b_stream + out_bytes
    unique_a = (shape.k * shape.item_bytes if plan.loop == "gemv" and shape.m == 1
                else shape.m * shape.k * shape.item_bytes)
    if plan.loop == "live":
        panel_a = shape.m * shape.k * shape.item_bytes
        panel_b = shape.n * shape.k * shape.item_bytes
    unique_b = shape.n * shape.k * shape.item_bytes
    unique_c = out_bytes
    if resident_a:
        unique_a = 0
    if resident_b:
        unique_b = 0
    if resident_c:
        unique_c = 0
    unique_bytes = unique_a + unique_b + unique_c
    sat = rates.core_saturation_workers
    chain = 0.0
    if rates.memory_bandwidth_bytes_per_ns:
        # The saturating team size falls continuously with the live working
        # set. Small footprints keep the core roof; large footprints collapse
        # toward the shared DRAM roof.
        fit = 1.0 / (1.0 + (unique_bytes / rates.working_set_half_bytes) **
                     rates.working_set_alpha)
        sat = (rates.dram_saturation_workers +
               (rates.core_saturation_workers - rates.dram_saturation_workers) *
               fit)
        sat_workers = sat * rates.parallel_efficiency / (
            1.0 + rates.worker_coordination * max(0.0, sat - 1.0))
        effective_workers = min(effective_workers, sat_workers)
        compute = executed_flops * compute_rate / effective_workers
        full_panel = kernel.mr * shape.k * shape.item_bytes
        live_k = plan.k_block if plan.k_block else shape.k
        block_panel = kernel.mr * live_k * shape.item_bytes
        cache = rates.cache_bytes
        intra = (max(0.0, (block_panel - cache) / cache) if cache else 0.0)
        inter = (max(0.0, (full_panel - cache) / max(cache, full_panel))
                 if cache else 0.0)
        visits = 1
        if plan.loop == "pc_jc_ic":
            visits = micro_nt
        elif plan.loop == "ic_pc_jc":
            visits = micro_mt
        reuse = (1.0 + rates.cache_overflow_stall * intra +
                 rates.reuse_visit_stall * inter * max(0, visits - 1) ** 0.5)
        compute *= reuse
        memory_workers = min(sat, 1.0 + (workers - 1) * rates.parallel_efficiency)
        bandwidth = unique_bytes / (rates.memory_bandwidth_bytes_per_ns *
                                    memory_workers)
        if plan.loop == "gemv":
            panels = micro_nt if shape.m == 1 else micro_mt
            waves = ceil_div(panels, workers)
            tau = (rates.gemv_m1_chain_ns if shape.m == 1
                   else rates.gemv_n1_chain_ns)
            chain = waves * shape.k * tau
    else:
        bandwidth = 0.0
    tile_events = mt * nt * kt
    issue = tile_events * rates.issue_ns_per_tile
    k_overhead = ((kt - 1) * mt * nt * rates.k_block_ns_per_tile
                  if plan.k_block else 0.0)
    floor = max(rates.latency_floor_ns,
                dispatch + sync + alloc + streaming + issue + k_overhead,
                chain)
    contention = (rates.team_contention * max(compute, bandwidth, floor) *
                  max(0.0, workers - sat)
                  if rates.memory_bandwidth_bytes_per_ns else 0.0)
    roof = max(compute, bandwidth, floor) + contention

    if plan.persistent_b:
        prepare = pack_b + alloc
        forward_pack_b = 0.0
    else:
        prepare = 0.0
        forward_pack_b = pack_b
    forward_once = pack_a + forward_pack_b + roof
    total = prepare + calls * forward_once
    intensity = useful_flops / stream_bytes if stream_bytes else 0.0
    return GemmEstimate(prepare, forward_once, total, a_bytes, b_bytes,
                        useful_flops, executed_flops, workers, a_events,
                        b_events, dispatch_events, streaming_events, za_bytes,
                        za_tile_events, executed_flops, stream_bytes,
                        intensity, compute, bandwidth, floor, tile_events,
                        plan.loop if plan.loop in ("gemv", "live") else "gemm",
                        plan.k_block)


def candidate_plans(kernel: GemmKernel, workers=(1, 2, 4, 8, 10), *,
                    include_gemv: bool = True):
    """Return deterministic plans from the FOLDA schedule product space.

    A kernel with ``small_m`` contributes a predicated tail policy. A kernel
    with ``supports_gemv`` contributes packed GEMV candidates, including
    multi-worker splits of the long panel axis. Both are plan-level
    capabilities, so the selector compares them with the rectangular SME path
    instead of embedding an M threshold in the runtime.
    """
    if not kernel.self_hosted:
        raise ValueError("external library is not a FOLDA primary backend")
    tails = ("padded", "predicated") if (
        kernel.small_m or kernel.supports_predicated_tail) else ("padded",)
    result = [
        GemmPlan(kernel.name, "ic_pc_jc", 1, False, False,
                 tail_policy=tail)
        for tail in tails
    ]
    if include_gemv and kernel.supports_gemv:
        result.append(GemmPlan(kernel.name, "gemv", 1, False, True, True))
    for w in workers:
        if type(w) is not int or w <= 0:
            raise ValueError("invalid worker list")
        if include_gemv and kernel.supports_gemv and w > 1:
            result.append(GemmPlan(kernel.name, "gemv", w, False, True, True))
        for tail in tails:
            result.append(GemmPlan(kernel.name, "ic_pc_jc", w, True, False,
                                   tail_policy=tail))
        if kernel.supports_prepacked_b:
            for tail in tails:
                result.append(GemmPlan(kernel.name, "pc_jc_ic", w, False, True,
                                       tail_policy=tail))
                result.append(GemmPlan(kernel.name, "pc_jc_ic", w, False, True,
                                       True, tail))
    result.append(GemmPlan(kernel.name, "live", 1, False, False))
    return tuple(result)


def _plans_for_shape(shape: GemmShape, kernel: GemmKernel) -> tuple[GemmPlan, ...]:
    """Expand the common candidate set with a cache-sized K-block when useful."""
    base = list(candidate_plans(kernel))
    panel_bytes = kernel.mr * shape.k * shape.item_bytes
    if panel_bytes <= 512 * 1024:
        return tuple(base)
    block = min(shape.k, 1024)
    base.extend(replace(plan, k_block=block) for plan in base
                if plan.loop not in ("gemv", "live") and plan.k_block == 0)
    return tuple(base)


def choose(shape: GemmShape, kernel: GemmKernel, rates: GemmRates,
           calls: int = 1, *, memory_limit: int | None = None,
           worker_budget: int | None = None,
           resident_a: bool = False, resident_b: bool = False,
           resident_c: bool = False) -> tuple[GemmPlan, GemmEstimate]:
    """Choose the lowest estimated plan with a deterministic tie break."""
    calls = _positive_calls(calls)
    if worker_budget is not None and (type(worker_budget) is not int or
                                      worker_budget < 1):
        raise ValueError("invalid worker budget")
    scored = []
    for plan in _plans_for_shape(shape, kernel):
        if worker_budget is not None and plan.workers > worker_budget:
            continue
        # A small-M kernel must explicitly advertise support before it can be
        # used to avoid the main 16-row path.  The current prototype still
        # uses the same kernel contract, so it only enables prepacked plans.
        try:
            value = estimate(shape, kernel, plan, rates, calls,
                             memory_limit=memory_limit,
                             resident_a=resident_a, resident_b=resident_b,
                             resident_c=resident_c)
        except ValueError:
            continue
        scored.append((value.total_ns, value.waste_ratio, plan.workers,
                       plan.loop, int(plan.persistent_b), plan.tail_policy,
                       plan.k_block, plan))
    if not scored:
        raise ValueError("no feasible GEMM plan")
    _, _, _, _, _, _, _, plan = min(scored, key=lambda item: item[:-1])
    return plan, estimate(shape, kernel, plan, rates, calls,
                          memory_limit=memory_limit,
                          resident_a=resident_a, resident_b=resident_b,
                          resident_c=resident_c)


def choose_distribution(shapes: tuple[GemmShape, ...], kernel: GemmKernel,
                       rates: GemmRates, calls: int = 1, *,
                       weights: tuple[float, ...] | None = None,
                       objective: str = "geomean",
                       memory_limit: int | None = None) -> tuple[GemmPlan, tuple[GemmEstimate, ...]]:
    """Choose one robust plan from a measured shape distribution.

    This is the offline calibration objective for a deployment class.  It
    keeps the runtime candidate selector shape-aware, while preventing a
    single peak GEMM from defining the device profile.  ``geomean`` treats
    multiplicative speed changes symmetrically and ``expected`` accepts the
    supplied workload weights.
    """
    if not shapes or any(not isinstance(s, GemmShape) for s in shapes):
        raise ValueError("shape distribution must be non-empty")
    if objective not in ("geomean", "expected"):
        raise ValueError("unknown distribution objective")
    if weights is None:
        weights = tuple(1.0 for _ in shapes)
    if len(weights) != len(shapes) or any(not isfinite(x) or x <= 0 for x in weights):
        raise ValueError("invalid shape weights")
    candidates = list(candidate_plans(kernel))
    max_k = max(s.k for s in shapes)
    if max_k > 2048:
        block = min(max_k, 1024)
        candidates.extend(replace(plan, k_block=block) for plan in candidates
                          if plan.loop not in ("gemv", "live") and plan.k_block == 0)
    scored = []
    for plan in candidates:
        try:
            estimates = tuple(estimate(s, kernel, plan, rates, calls,
                                      memory_limit=memory_limit) for s in shapes)
        except ValueError:
            continue
        if objective == "geomean":
            total_weight = sum(weights)
            score = exp(sum(w * log(e.total_ns) for w, e in zip(weights, estimates)) /
                        total_weight)
        else:
            total_weight = sum(weights)
            score = sum(w * e.total_ns for w, e in zip(weights, estimates)) / total_weight
        scored.append((score, plan.loop, plan.workers, plan.tail_policy,
                       int(plan.persistent_b), plan.k_block, plan, estimates))
    if not scored:
        raise ValueError("no feasible distribution plan")
    _, _, _, _, _, _, plan, estimates = min(scored,
                                            key=lambda item: item[:-2])
    return plan, estimates


def apple_m4_kernel() -> GemmKernel:
    """Return the Apple M4 SME contract used by the volume selector."""
    return GemmKernel("folda_sme", 32, 32, 512, 256, 1024,
                      supports_prepacked_b=True, supports_gemv=True,
                      self_hosted=True, isa="sme", svl_fp32=16, za_tiles=4,
                      supports_predicated_tail=True)


def apple_m4_rates() -> GemmRates:
    """Return the M4 priors recorded with the GEMM model."""
    return GemmRates(flop_ns=1.0 / 2500.0,
                     gemv_flop_ns=1.0 / 80.0,
                     neon_flop_ns=1.0 / 600.0,
                     live_flop_ns=1.0 / 80.0,
                     pack_a_ns_per_byte=0.03,
                     memory_bandwidth_bytes_per_ns=120.0,
                     cache_bytes=512 * 1024,
                     issue_ns_per_tile=14.0,
                     k_block_ns_per_tile=8.0,
                     sme_enter_ns=40.0,
                     sme_exit_ns=40.0,
                     team_wake_ns=1500.0)


def price_shape(shape: GemmShape, calls: int = 1, *,
                kernel: GemmKernel | None = None,
                rates: GemmRates | None = None,
                memory_limit: int | None = None,
                worker_budget: int | None = None,
                resident_a: bool = False, resident_b: bool = False,
                resident_c: bool = False
                ) -> tuple[GemmPlan, GemmEstimate]:
    """Price one remaining dense multiply with the GEMM selector."""
    return choose(shape,
                  kernel if kernel is not None else apple_m4_kernel(),
                  rates if rates is not None else apple_m4_rates(),
                  calls, memory_limit=memory_limit,
                  worker_budget=worker_budget,
                  resident_a=resident_a, resident_b=resident_b,
                  resident_c=resident_c)
