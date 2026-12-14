# Visible intervals and attention scheduling

This experiment runs one group of query heads sharing K and V on an Apple M4.
Q is contiguous in [query token, head, feature] order. K and V each have shape
[KV length, feature]. The queries occupy the final positions of the KV history.
A window of zero uses the full causal prefix. The current SME implementation
requires a 16-element streaming FP32 vector, KV length and feature width divisible
by 64, and nonempty intervals. All tests use finite FP32 inputs without dropout.

[The compiler](../../compiler/folda/intervals.py) covers contiguous query rows with
rectangles aligned to 16 rows and 64 keys. Both GEMMs use the same key interval.
Softmax reads only the exact visible entries and zeros both masked ends. Division
is deferred to the output. Each score tile lives until the corresponding value
product completes. The event stream can run the current Softmax while the matrix
thread consumes the previous probabilities and produces the next scores.
[The runtime](../../compiler/folda/intervals.h) interprets these events using the
existing SME kernels or Accelerate and dispatch groups. It expects trusted plans
from the Python driver. Native output and workspace are preallocated. KV layout
conversion on SME and runtime synchronization are included on every call.

The area planner minimizes rounded work plus a per-tile charge. The pipeline
planner adds uncovered vector work. Both enforce the same peak score budget as
a sequential 256-row tile. Two live tiles grow from opposite ends of one array.
The budget applies to scores only. See the separate total workspace column.
The planners target a fixed dependency order. They do not search arbitrary graphs.

| Method | Matrix path | Rows | Softmax tasks | Overlap |
|---|---|---:|---:|---|
| acc / acc_pipe | Accelerate | 256 | 4 / 3 | no / yes |
| fixed | SME | 256 | 4 | no |
| sync3 / pipe | SME | 256 | 3 | no / yes |
| half | SME | 128 | 3 | yes |
| joint / joint_sync | SME | area planner | 3 | yes / no |
| flow / flow_sync | SME | pipeline planner | 3 | yes / no |
| torch | PyTorch SDPA with expanded KV views | framework | 4 requested | framework |

The screen also tests 64-row tiles and an individual 262144-element score cap.
Static masks and plans are prepared before timing. The reported plan time covers
partitioning, event construction and conversion into tables. PyTorch SDPA includes
output allocation and conversion to token-major order. Accelerate can use internal
threads alongside dispatch tasks. Four threads are requested per library. No claim
of fixed physical core assignment follows. Use sync3 versus pipe to isolate order.

Run from the repository root on a Linux host with SSH alias mac. The target needs
an existing Python environment with CPU PyTorch (tested with 2.8.0), Apple Clang
and Accelerate. Each run creates a separate directory on both machines. Replace
the absolute Python path below with that on the Mac.

```bash
py=/absolute/path/to/venv/bin/python
for phase in screen verify flow; do
  bash benchmarks/gqa/remote.sh "output/$phase" "$phase" "$py"
  python3 benchmarks/gqa/summarize.py "output/$phase"
done
python3 benchmarks/gqa/plot.py output/verify output/flow output/attention.pdf
```

Use `bash benchmarks/gqa/collect.sh output/verify` to reconnect after a network
interruption. Raw JSON includes seeds, first calls, randomized rounds, FP64
errors, plans, workspace and three extra timing traces. The trace fields in
order are score, submit, wait, value and setup. The latter includes packing.
Timing uses three warmups then six rounds for screening or twelve for validation.
The summary is the median of per-process medians. Absolute error must be below
1e-4 for every method. Run the compiler unit tests to compare both planners to
exhaustive enumeration of small interval sets.

## M4 observations

On five multi-tile shapes, pipe versus sync3 reduced median latency by 16.9%
to 36.2% (geometric mean speedup 1.332×). The one-token and 16-token cases
have a single tile and no opportunity for this overlap. Accelerate was faster
there. On the four new planner validation shapes, flow versus half achieved
1.002× geometric mean, with two wins. Static Python planning alone took
31–450 ms on these four shapes. The planner remains experimental.

## Moving the probability transpose

The [placement pass](../../compiler/folda/placement.py) keeps the score tile at 128 rows.
It represents the value product as a sequence of row strips. Each strip has the
entire key dimension, so no row reduction is split. A symbolic walk checks slot
lifetimes, joins and row coverage before invoking the [SME backend](../../compiler/folda/placement.h).
The native bridge accepts trusted event tables only. Its output allocation
includes the final partial group padded to 16 rows. The score product can
temporarily use the corresponding dead output rows to pack the queries.

The pilot compares fixed strips and moving the transpose onto the Softmax
workers. The independent run uses eight other shapes and five processes. The
selected stream policy chooses the largest 16-row multiple fitting 1 MiB for
the aligned key width, capped by the remaining rows. It also issues the next
Softmax before joining the previous job. Three serial dispatch queues preserve
per-lane order across tiles. A lane retains its own scratch interval even as key
widths change. Queue construction and destruction are timed.

| Holdout control | Output product | Dispatch |
|---|---|---|
| whole | all rows at once | original join order |
| queued | all rows at once | original order, serial queues |
| early | all rows at once | submit before join |
| cap | bounded strip | original join order |
| stream | bounded strip | submit before join |
| s16 | fixed 16 rows | original join order |

The two original SME pipelines and both 128-row and 256-row Accelerate pipelines
are retained. The PyTorch reference timing is skipped for the two logical
score matrices larger than 2^27 elements. All shapes use a separate tiled FP64
reference. The six placement methods also require bitwise agreement. The
follow-up ablation compares staged packing, immediate use at distinct addresses,
and immediate reuse of one address range with identical 16-row products and
early submission.

```bash
for phase in pilot holdout ablate; do
    bash benchmarks/gqa/remote.sh "output/$phase" "$phase" "$py"
    python3 benchmarks/gqa/summarize.py "output/$phase"
done
python3 benchmarks/gqa/placement_plot.py output/holdout
```

On the eight-shape M4 holdout, stream versus whole had a geometric mean
speedup of 1.136× with six wins. Against s16 the ratio was 1.010×. Against
Accelerate at 128 rows it was 0.981×. The largest gain over whole occurred
at 512 queries with 16384 keys and eight heads sharing one KV group. The
single-token case favored Accelerate. These measurements describe synthetic
CPU forwards with reusable plans. They do not establish a model-level gain.

In the follow-up, holding immediate 16-row consumption fixed and changing
only the scratch address lowered latency by 23.82% and 20.17% on the two
16384-key shapes. The effect was below 0.5% for the 2048- and 4096-query
examples. The measurements do not identify a particular cache or TLB effect.
