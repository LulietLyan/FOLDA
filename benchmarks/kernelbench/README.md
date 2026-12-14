# KernelBench on Apple M4

Run from the repository root on macOS with Apple Clang, SME2 and a streaming vector length of 512 bits. Use an isolated Python environment. The dependency set was tested with Python 3.9 and PyTorch 2.8.0. This CPU adaptation measures inference latency. It does not reproduce the official GPU leaderboard.

```bash
python3 -m pip install -r benchmarks/kernelbench/requirements.txt
git clone https://github.com/ScalingIntelligence/KernelBench.git /tmp/kb
git -C /tmp/kb checkout 423217d9fda91e0c2d67e4a43bf62f96f6d104f1
bash benchmarks/kernelbench/run.sh /tmp/kb output/conv conv
bash benchmarks/kernelbench/run.sh /tmp/kb output/main dense
python3 -B benchmarks/kernelbench/summarize.py output
```

The main table has 100 rows. The 63 convolution cases are framework replays checking finite, repeatable outputs. The 37 matrix cases compare generated regions with the original full forward and a double-precision reference. Both maximum absolute errors must be below 1e-4. Only validated pairs enter speedup statistics. Repeating a command resumes completed per-case records. Use a new folder for different sources.

Optional separate stages include `verify` for Accelerate vs. SME, `peer` for nine fixed TorchInductor comparisons, `pool` for spatial means, and `matched` for same-formula library controls. Use output/accel, output/peer, output/pool and output/matched respectively. Keep result folders separate. For the peer stage, inspect per-seed JSON directly.

Task definitions remain in the external checkout. The [catalog](catalog.json) contains derived source fragments covered by the [KernelBench license](LICENSE.KernelBench).
