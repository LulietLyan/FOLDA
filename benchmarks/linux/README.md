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
