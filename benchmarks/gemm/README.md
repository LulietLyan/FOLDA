# Apple M4 GEMM 体积实验

本实验在 Apple M4 上比较当前 FOLDA 选择器、Accelerate 和 MpGEMM。Accelerate 使用 `BLAS_THREADING_MULTI_THREADED`，由框架决定单线程或多线程。MpGEMM 使用 `dispatch_row_sgemm`。形状网格为 \(M,N,K\in\{1,2,4,\ldots,16384\}\)，共 3375 点。算法模型见仓库 [README](../../README.md)。协议见 [protocol.txt](protocol.txt)。归档数据见 [results/gemm](../../results/gemm/summary.md)。

测量必须在 Apple M4 上进行。本仓库的编译和计时命令在 `ssh mac` 执行。

## 环境

- Apple M4，Clang，C++17。
- FOLDA 内核：`compiler/folda/gemm.cpp`、`compiler/folda/gemm.h`、`compiler/folda/gemm_sme.cpp`。
- Accelerate：`BLASSetThreading(BLAS_THREADING_MULTI_THREADED)`。扫描开始时清除 `VECLIB_MAXIMUM_THREADS`。
- MpGEMM：no-SVE 静态库，主接口 `dispatch_row_sgemm`。当前主机上的库位于
  `~/LiangJM_Workspace/related-bench-20261218/src/MPGEMM/src`。
- 绘图需要 NumPy 和 Matplotlib。本机可用 `/Users/sorenliang/miniconda3/bin/python`。

## 计划器测试

这些测试不需要实机计时，可在任意主机运行。

```bash
cd /path/to/FOLDA
PYTHONPATH=compiler python3 -B -m unittest compiler.tests.test_gemm_plan compiler.tests.test_fused_plan
```

## 在 M4 上构建扫描程序

把仓库中的当前内核和扫描驱动放到 M4 工作目录后执行。下面以
`~/LiangJM_Workspace/folda-gemm-volume` 为例。

```bash
ssh mac
export FOLDA_REPO=/path/to/FOLDA
export BASE=~/LiangJM_Workspace/folda-gemm-volume
export MPGEMM=~/LiangJM_Workspace/related-bench-20261218/src/MPGEMM/src
mkdir -p "$BASE"/{include/folda,src,build,results,logs}
cp "$FOLDA_REPO/compiler/folda/gemm.h" "$FOLDA_REPO/compiler/folda/gemm.cpp" \
   "$FOLDA_REPO/compiler/folda/gemm_sme.cpp" "$BASE/include/folda/"
cp "$FOLDA_REPO/benchmarks/gemm/scan_steady_volume.cpp" "$BASE/src/"

clang++ -O2 -std=c++17 -mcpu=apple-m4 -I "$BASE/include" \
  -c "$BASE/include/folda/gemm.cpp" -o "$BASE/build/gemm.o"
clang++ -O2 -std=c++17 -mcpu=apple-m4 -I "$BASE/include" \
  -c "$BASE/include/folda/gemm_sme.cpp" -o "$BASE/build/gemm_sme.o"
clang++ -O0 -std=c++17 -I "$BASE/include" -I "$MPGEMM" \
  -c "$BASE/src/scan_steady_volume.cpp" -o "$BASE/build/scan.o"
clang++ -O0 "$BASE/build/scan.o" "$BASE/build/gemm.o" "$BASE/build/gemm_sme.o" \
  "$MPGEMM/libmatmul_nosve.a" -framework Accelerate \
  -o "$BASE/build/scan_steady_volume"
```

计时驱动使用 `-O0` 和 `gettimeofday`。FOLDA 内核使用 `-O2 -mcpu=apple-m4`。

## 运行

每个形状只采集稳态窗口。打包之后，单点上限为 5000 ms。B 在计时前打包一次。FOLDA 调用 `folda_execute_auto`，worker 预算为 10。

```bash
unset VECLIB_MAXIMUM_THREADS
cd "$BASE"
# 冒烟：少量定向形状
./build/scan_steady_volume results/smoke.csv smoke
# 定向复核
./build/scan_steady_volume results/directed.csv directed
# 全体积。已写入的形状会跳过，可续跑。
./build/scan_steady_volume results/steady_volume.csv
```

正确性相对 Accelerate 抽样检查。绝对误差不超过 \(2\cdot 10^{-3}\sqrt{K}\)，或相对误差不超过 \(2\cdot 10^{-3}\)，该点才有效。比值定义为

\[
100\cdot t_{\mathrm{Accelerate}}/t_{\mathrm{method}}.
\]

高于 100 表示该方法快于 Accelerate。CSV 中名为 `row_*` 的列记录 `dispatch_row_sgemm` 的测量值。

扫描完成后，把 `steady_volume.csv` 放回仓库的 `results/gemm/steady_volume.csv`。

## 复算与绘图

在仓库根目录：

```bash
python3 -B benchmarks/gemm/summarize.py
/Users/sorenliang/miniconda3/bin/python -B benchmarks/gemm/plot_volume_3d.py
```

绘图沿用 MpGEMM 的三维立方体加切片布局：切片为 \(K=4096\)、\(M=1\)、\(N=4096\)，图上方不加副标题，字体为 Times New Roman，色标为 0–200。输出写入 `results/gemm/`。
