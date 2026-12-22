# FOLDA physical GEMM model

The current algorithm is described in [docs/algorithm.md](../../docs/algorithm.md).
The semantic contract and lifecycle algebra remain unchanged. The plan
selector prices the physical work emitted by the Armv9 execution path.

For a kernel panel of \(r\times c\), the packed operand sizes are

\[
A_p=\lceil M/r\rceil rK s,\qquad
B_p=\lceil N/c\rceil cK s,
\]

where \(s\) is the element size. The B term therefore retains the full panel
width when \(N<c\). For SME, a predicated edge is priced by its active ZA
topology. A \(1\times 32\) edge on SVL 16 emits two \(16\times16\) outer-product
groups per reduction step. Useful FLOP remains a semantic quantity and is no
longer used as the sole execution price.

Each candidate is scored with one multi-ceiling roofline:

\[
T=\max(T_{\mathrm{compute}},T_{\mathrm{DRAM}},T_{\mathrm{chain}})
  +T_{\mathrm{launch}}+T_{\mathrm{stream}}+T_{K}+T_{\mathrm{contention}}
  +T_{\mathrm{pack}}+T_{\mathrm{wake}}.
\]

SME, NEON and packed GEMV keep distinct compute peaks. They share one DRAM
roof. Compulsory traffic is the unique operand and output bytes

\[
Q=A+B+C,
\]

with a compact \(K\)-vector for \(M=1\) GEMV. Loop order changes reuse, not the
bytes that must cross DRAM at least once.

The saturating team size is a continuous function of that working set:

\[
\phi(Q)=\bigl(1+(Q/Q_{1/2})^{\alpha}\bigr)^{-1},\qquad
p_{\mathrm{sat}}(Q)=p_{\mathrm{DRAM}}+(p_{\mathrm{core}}-p_{\mathrm{DRAM}})\phi(Q).
\]

A small footprint keeps the core roof. A large footprint collapses toward the
shared DRAM roof. Extra workers beyond \(p_{\mathrm{sat}}(Q)\) pay a contention
price proportional to the attained roof. Each extra worker also pays a team
wakeup and join. Short work therefore stays on one core unless the saved roof
exceeds that team cost. This replaces the former medium, dense and
bandwidth-rectangle worker roofs.

Intra-tile cache overflow and inter-tile reuse visits stall the compute roof.
A private K-block remains a candidate when the live panel exceeds the cache
prior; it wins only when the saved stall exceeds the extra reduction launches.
Packed GEMV adds a reduction-chain term. \(M=1\) broadcasts one scalar across a
wide accumulator set. \(N=1\) updates a column with a longer K-serial chain, so
the same price can keep tall \(N=1\) on the rectangular path.

The candidate set contains the following FOLDA paths.

- rectangular SME or NEON tiles
- predicated SME edge topology
- row-panel and B-stationary ownership
- packed GEMV for every \(M=1\) or \(N=1\) shape
- a serial live row-major layout that skips 32-wide packing when \(N>1\);
  its issued work follows the 8-wide, 4-wide or scalar remainder of the live
  microkernel
- a private K-block accumulator when the panel working set exceeds the cache
  prior

The native `folda_choose_schedule` enumerates the same family with the M4
roofline prior. GEMV, NEON and SME remain legal members of one product; the
unified price decides among them.

The native priors are compile-time profile constants:
`FOLDA_SME_PEAK_FLOPS_PER_NS`, `FOLDA_GEMV_PEAK_FLOPS_PER_NS`,
`FOLDA_NEON_PEAK_FLOPS_PER_NS`, `FOLDA_MEMORY_BANDWIDTH_BYTES_PER_NS`,
`FOLDA_KBLOCK_CACHE_BYTES`, `FOLDA_WORKING_SET_HALF_BYTES`,
`FOLDA_WORKING_SET_ALPHA`, `FOLDA_DRAM_SATURATION_WORKERS`,
`FOLDA_CORE_SATURATION_WORKERS`, `FOLDA_TEAM_CONTENTION`,
`FOLDA_CACHE_OVERFLOW_STALL`, `FOLDA_REUSE_VISIT_STALL`,
`FOLDA_GEMV_M1_CHAIN_NS`, `FOLDA_GEMV_N1_CHAIN_NS`,
`FOLDA_PACK_A_NS_PER_BYTE`, `FOLDA_LIVE_PEAK_FLOPS_PER_NS` and
`FOLDA_TEAM_WAKE_NS`. Packed paths pay \(T_{\mathrm{pack}}\) for the A-panel
rearrangement. The live path pays zero pack and uses the live peak, scaled by
the active row and column topology of the live microkernel. A bound plan
caches the chosen schedule for later calls with the same worker budget and
lifecycle. Replacing those prices does not change the candidate set or the
execution contract.

`folda_choose_schedule_ex` additionally returns `k_block`. A zero value means
full-K accumulation. A positive value causes each worker to reduce private
K-block tiles into a private accumulator and write the output tile once.

Fusion candidates may additionally expose `fusion_saved_bytes` and a
bandwidth rate. The dynamic program converts those bytes into a shape-specific
steady saving when the producer and consumer share a fusion group.

Offline calibration can call `choose_distribution` with decode, prefill and
projection strata. Runtime selection remains adaptive and evaluates the same
physical candidate family for the current shape.
