"""Lifecycle-aware planning for FOLDA's sequential fused dataflow.

The solver keeps rectangular tile plans, layout transitions, packed-weight
lifetime, and shape-dependent fusion savings in one dynamic program. Its
primary plan set is self-hosted and independent of Torch, so QKV, SwiGLU,
attention subgraphs, or a small exported graph region use the same contract.
External entries exist only for explicit reference experiments.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

from .gemm_plan import apple_m4_rates
from .price import price_linear


@dataclass(frozen=True)
class ChainCandidate:
    name: str
    layout_in: str | None
    layout_out: str
    run_ns: float
    launch_ns: float = 0.0
    pack_key: str | None = None
    pack_ns: float = 0.0
    bank_bytes: int = 0
    arena_bytes: int = 0
    layout_cost_ns: float = 0.0
    fusion_group: str | None = None
    fusion_saving_ns: float = 0.0
    # Shape-dependent fusion price.  The producer may expose the bytes that
    # remain in the consumer-visible lifetime.  The solver converts those
    # bytes to time when a calibrated bandwidth is supplied, instead of using
    # one constant launch saving for every shape.
    fusion_saved_bytes: int = 0
    fusion_bandwidth_bytes_per_ns: float = 0.0
    fusion_cache_bytes: int = 0
    self_hosted: bool = True

    def __post_init__(self):
        if not self.name or not self.layout_out:
            raise ValueError("invalid chain candidate")
        if self.layout_in is not None and not self.layout_in:
            raise ValueError("invalid input layout")
        values = (self.run_ns, self.launch_ns, self.pack_ns,
                  self.layout_cost_ns, self.fusion_saving_ns,
                  self.fusion_bandwidth_bytes_per_ns)
        if any(not isfinite(x) or x < 0 for x in values):
            raise ValueError("invalid chain cost")
        if type(self.fusion_saved_bytes) is not int or self.fusion_saved_bytes < 0:
            raise ValueError("invalid fusion byte saving")
        if type(self.fusion_cache_bytes) is not int or self.fusion_cache_bytes < 0:
            raise ValueError("invalid fusion cache size")
        if self.fusion_cache_bytes and self.fusion_saved_bytes > self.fusion_cache_bytes:
            raise ValueError("fusion saving exceeds cache budget")
        if type(self.bank_bytes) is not int or type(self.arena_bytes) is not int:
            raise ValueError("invalid chain storage")
        if min(self.bank_bytes, self.arena_bytes) < 0:
            raise ValueError("invalid chain storage")
        if self.pack_key is None and (self.pack_ns or self.bank_bytes):
            raise ValueError("packed storage needs a pack key")


@dataclass(frozen=True)
class ChainOp:
    name: str
    candidates: tuple[ChainCandidate, ...]

    def __post_init__(self):
        if not self.name or not self.candidates:
            raise ValueError("chain operation needs candidates")


@dataclass(frozen=True)
class ChainPlan:
    choices: tuple[str, ...]
    prepare_ns: float
    steady_ns: float
    total_ns: float
    bank_bytes: int
    arena_bytes: int
    transitions: int
    fusion_savings_ns: float


@dataclass(frozen=True)
class _Label:
    prepare_ns: float
    steady_ns: float
    bank_bytes: int
    arena_bytes: int
    packed: frozenset[str]
    layout: str | None
    fusion_group: str | None
    transitions: int
    fusion_savings_ns: float
    choices: tuple[str, ...]


def _dominates(a: _Label, b: _Label, calls: int) -> bool:
    at = a.prepare_ns + calls * a.steady_ns
    bt = b.prepare_ns + calls * b.steady_ns
    return (at <= bt and a.bank_bytes <= b.bank_bytes and
            a.arena_bytes <= b.arena_bytes and
            (at < bt or a.bank_bytes < b.bank_bytes or
             a.arena_bytes < b.arena_bytes))


def solve_chain(ops: tuple[ChainOp, ...], calls: int = 1, *,
                memory_limit: int | None = None,
                allow_external: bool = False) -> ChainPlan:
    """Choose a lifecycle-aware plan for a sequential fused region.

    ``calls`` prices one-time packing separately from steady execution.  A
    candidate with the same ``pack_key`` as an earlier candidate reuses its
    packed weight and does not pay preparation twice.  Layout mismatches pay
    the later candidate's conversion cost.  Consecutive candidates with the
    same ``fusion_group`` receive the later candidate's launch saving.
    """
    if not ops or type(calls) is not int or calls <= 0:
        raise ValueError("invalid fused chain")
    if memory_limit is not None and (type(memory_limit) is not int or memory_limit < 0):
        raise ValueError("invalid memory limit")
    labels = [_Label(0.0, 0.0, 0, 0, frozenset(), None, None, 0, 0.0, ())]
    for op in ops:
        next_labels: list[_Label] = []
        for old in labels:
            for cand in op.candidates:
                if not allow_external and not cand.self_hosted:
                    continue
                packed = old.packed
                prepare = old.prepare_ns
                bank = old.bank_bytes
                if cand.pack_key is not None and cand.pack_key not in packed:
                    packed = packed | {cand.pack_key}
                    prepare += cand.pack_ns
                    bank += cand.bank_bytes
                arena = max(old.arena_bytes, cand.arena_bytes)
                transition = old.layout is not None and cand.layout_in != old.layout
                layout_cost = cand.layout_cost_ns if transition else 0.0
                transition_count = old.transitions + int(transition)
                fused = (old.fusion_group is not None and
                         cand.fusion_group == old.fusion_group)
                saving = cand.fusion_saving_ns if fused else 0.0
                if fused and cand.fusion_saved_bytes and cand.fusion_bandwidth_bytes_per_ns:
                    saving += (cand.fusion_saved_bytes /
                               cand.fusion_bandwidth_bytes_per_ns)
                steady = old.steady_ns + cand.run_ns + cand.launch_ns
                steady += layout_cost - saving
                total_bank = bank
                if memory_limit is not None and total_bank + arena > memory_limit:
                    continue
                item = _Label(
                    prepare, steady, total_bank, arena, packed,
                    cand.layout_out, cand.fusion_group, transition_count,
                    old.fusion_savings_ns + saving,
                    old.choices + (cand.name,),
                )
                if any(_dominates(x, item, calls) for x in next_labels):
                    continue
                next_labels = [x for x in next_labels
                               if not _dominates(item, x, calls)]
                next_labels.append(item)
        labels = next_labels
        if not labels:
            raise ValueError("no feasible fused plan")
    best = min(labels, key=lambda x: (
        x.prepare_ns + calls * x.steady_ns, x.bank_bytes + x.arena_bytes,
        x.choices))
    return ChainPlan(
        best.choices, best.prepare_ns, best.steady_ns,
        best.prepare_ns + calls * best.steady_ns,
        best.bank_bytes, best.arena_bytes, best.transitions,
        best.fusion_savings_ns,
    )


def gemm_candidate(name: str, m: int, n: int, k: int, *,
                   layout_in: str | None, layout_out: str,
                   pack_key: str | None = None, calls: int = 1,
                   fusion_group: str | None = None,
                   fusion_saved_bytes: int = 0) -> ChainCandidate:
    """Build a fused-chain candidate from the GEMM price of one multiply."""
    priced = price_linear(m, n, k, calls)
    pack_ns = priced.prepare_ns if pack_key is not None else 0.0
    bank_bytes = priced.compute.pack_b_bytes if pack_key is not None else 0
    bandwidth = apple_m4_rates().memory_bandwidth_bytes_per_ns
    return ChainCandidate(
        name, layout_in, layout_out, priced.forward_ns,
        pack_key=pack_key, pack_ns=pack_ns, bank_bytes=bank_bytes,
        fusion_group=fusion_group, fusion_saved_bytes=fusion_saved_bytes,
        fusion_bandwidth_bytes_per_ns=bandwidth if fusion_saved_bytes else 0.0,
    )
