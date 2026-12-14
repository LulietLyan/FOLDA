# Linux CPU baseline

Use [OpenBLAS v0.3.34](https://github.com/OpenMathLib/OpenBLAS/tree/v0.3.34) on non-Apple Armv8 and Armv9 CPUs. Build natively with the same interface, precision, version, thread budget and timing protocol. Record the actual CPU target and instruction support. AArch64 by itself does not identify the Arm ISA version or establish SME availability. A specialized build should name the target explicitly and report a separate result. Apple platforms use Accelerate.

This experiment uses GCC with OpenMP, CBLAS LP64, Python and PyTorch with TorchInductor. It was exercised on Linux x86-64 using PyTorch 2.7.0. Linux Arm hardware validation remains open. Start from clean output paths, inside a single allocated CPU domain. Set the CPU IDs according to the allocation.

```bash
git clone --depth 1 -b v0.3.34 https://github.com/OpenMathLib/OpenBLAS.git /tmp/openblas-src
git clone https://github.com/ScalingIntelligence/KernelBench.git /tmp/kb
git -C /tmp/kb checkout 423217d9fda91e0c2d67e4a43bf62f96f6d104f1
bash benchmarks/linux/build_openblas.sh /tmp/openblas-src /tmp/blas
THREADS=4 taskset -c 0-3 bash benchmarks/linux/run.sh /tmp/blas /tmp/kb/KernelBench/level2/51_*.py output/task51
python3 benchmarks/linux/summarize.py output/task51
```

The full graph includes a linear layer, subtraction, feature mean, logsumexp, GELU and a residual. Four methods run the same forward pass. The direct OpenBLAS implementation uses SGEMM and separate bias addition. TorchInductor compiles the original graph with static weights. Two methods share the contracted FP64 weights prepared by FOLDA. One explicitly converts inputs to FP64 and calls OpenBLAS DGEMV. The other widens FP32 elements during the dot product. The latter comparison includes allocation and conversion costs. We report parameter preparation separately.

The official shape uses 2048 rows. A synthetic single-row case checks the opposite regime without including another graph compiler run. Each method is checked against the original FP32 and FP64 forwards. The summary records the worst error, three process medians and their median. The first three calls after validation are warmups. Five randomized timing rounds follow. TorchInductor can use its own linked libraries. Keep its timings distinct from direct CBLAS calls.

## Additional compiler comparisons

[Relax, ASPLOS 2025](https://doi.org/10.1145/3676641.3716249) and [Scorch, CGO 2026](https://doi.org/10.1109/CGO68049.2026.11394842) are evaluated with the pinned implementations below. The measured systems are adaptations to CPU workloads. Results are specific to these graphs, package versions and call boundaries.

* `unified` applies [one FX rewrite](../../compiler/folda/demand.py) to task 51 and four synthetic graphs. The graphs have one or two consumers, with dense or compressed sparse row (CSR) parameters. All paths through the affine region must end in feature sums or means. Static coefficients are propagated backwards through forks and joins. One pointwise dot product per row and requested statistic replaces the projection. PyTorch executes the remaining graph. There is no independent residual copy removal here.
* `relax` is a separate ablation on the prior single-chain implementation. The graph with a read-only residual copy removed is a control. Both Relax graphs are constructed explicitly. One uses an external SGEMM, the other receives the same compact weights and native dot product as FOLDA. Both omit the residual copy and simplify logsumexp over a singleton finite value. Input DLPack wrapping precedes timing. Calls through the VM, external callbacks and output conversion are timed. No automatic discovery by Relax is assumed.
* `sparse` compares Scorch-generated expressions, a specialized Scorch matmul and a manually specified static weighted sum. This synthetic control does not count as automatic graph discovery. The separate `unified` run uses the specialized Scorch path with the original consumers. It records graph transformation and weight preparation together.

Use a fresh virtual environment. Tested with Linux x86-64 Python 3.12 and PyTorch 2.7.0, or Apple M4 Python 3.14 and PyTorch 2.10.0. Scorch builds native extensions on first use. The Linux commands assume the OpenBLAS prefix and pinned benchmark above.

```bash
python3 -m pip install apache-tvm==0.25.0 apache-tvm-ffi==0.1.12 ninja setuptools
git clone https://github.com/bobbyyyan/scorch /tmp/scorch
git -C /tmp/scorch checkout 2e5f25d15fe28ce487c9a78e4be27b969e387b0f
export SCORCH_SRC=/tmp/scorch MAX_JOBS=4
task=$(echo /tmp/kb/KernelBench/level2/51_*.py)
export TVM_CPU=icelake-server CXX=/usr/bin/g++ CC=/usr/bin/gcc
for mode in unified relax sparse; do
    taskset -c 0-3 bash benchmarks/linux/run.sh /tmp/blas "$task" "output/$mode" "$mode"
done
FOLDA_PHASE=verify taskset -c 0-3 bash benchmarks/linux/run.sh /tmp/blas "$task" output/verify relax
```

Replace the LLVM CPU model and processor IDs for each Linux host. On M4 use these commands in place of the Linux launches. Thread limits are set to four. Actual system scheduling may differ.

```bash
export TVM_CPU=apple-m4
for mode in unified relax sparse; do
    bash benchmarks/linux/run_m4.sh "$task" "output/$mode" "$mode"
done
FOLDA_PHASE=verify bash benchmarks/linux/run_m4.sh "$task" output/verify relax
```

Each phase uses three fresh processes. The control screens use five timed rounds after three warmups. Independent Relax verification and unified runs use fifteen timed rounds after three warmups. All use randomized method order. Timings are invalidated if a method fails the original FP32 or FP64 forward check at absolute error 1e-4. Inspect compilation, preparation, first calls and steady timings separately. First calls can reuse an extension cache.

```bash
for d in relax sparse verify; do
    python3 benchmarks/linux/summarize_peers.py "output/$d"
done
python3 benchmarks/linux/summarize_unified.py output/unified
PYTHONPATH=compiler python3 -B benchmarks/linux/audit.py /tmp/kb >output/audit.csv
base=$PWD
(
    cd output/unified
    export OMP_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PYTHONPATH="$PWD/src"
    export LD_LIBRARY_PATH="/tmp/blas/lib:${LD_LIBRARY_PATH:-}"
    for s in 2081 2441 2801; do
        python3 -B "$base/benchmarks/linux/check_matches.py" /tmp/kb \
            "$base/benchmarks/kernelbench/catalog.json" ../audit.csv "$s"
    done
) >output/checks.jsonl
```

### Observed limits

In a 100-task Level 2 audit the experimental rewrite matched tasks 18 and 51. Only task 51 passed all three seeds on both machines. Task 18 failed against the FP32 reference on M4 and passed on Xeon. These figures apply only to this transformation. No full-suite speedup follows from them.

| Full forward, steady median in ms | M4 | Xeon Gold 6348 |
|---|---:|---:|
| Task 51, Relax with platform SGEMM | 162.485 | 442.802 |
| Task 51, automatic rewrite alone | 3.576 | 19.135 |
| Task 51, Relax with shared contracted dot | 2.425 | 10.860 |
| Synthetic CSR, two consumers, Scorch matmul | 0.560 | 1.368 |
| Synthetic CSR, two consumers, automatic rewrite | 0.086 | 0.116 |

For the CSR example, preparing the graph and parameters took 1.763 ms on M4 and 4.574 ms on Xeon. The workload has 256 rows, 2048 input and output features and 1% nonzero probability. Scorch matmul is its specialized library path. A comparison with the shared contracted dot isolates the remaining framework and graph costs. The ordinary SGEMM comparison also changes algorithmic work.
