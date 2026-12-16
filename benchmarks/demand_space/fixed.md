# 固定 FOLDA 计划后的 M4 算子优化

**结论**　保留原版 FOLDA 选择的每一组消费者、每一个独立读数和恢复矩阵，在算子内部同时完成输入扩展、投影、归约、输出恢复和偏置相加。原有七个受控合成图上，相对同批重放的原版 FOLDA，完整前向几何平均加速 **1.918×**。固定双行打包策略后，另取三个新种子复测为 **1.875×**。这些结果只针对 Apple M4 单线程上已优化的读数算子。不涉及模型服务、注意力或者解码提速。

[算子实现](../../compiler/folda/readout_fixed.py) · [双行内核](../../compiler/folda/readout_blocked.cpp) · [策略入口](../../compiler/folda/readout_tuning.py) · [主表](../../results/demand_space/fixed.csv) · [新种子](../../results/demand_space/fixed_holdout.csv) · [布局对照](../../results/demand_space/fixed_layout.csv)

## 两层决策共用一份程序表示

[SMEPilot §4](https://arxiv.org/abs/2606.16332) 按算子形状和硬件特征安排 CPU、SME 与数据布局，把静态权重打包移出请求路径。本实验借鉴该思路，直接读取 FOLDA 已生成的 `Grouped` 对象。没有接入另一套模型运行时，没有比较两套系统，也没有用线程并行叠加收益。

```text
     Frozen FX graph
            |
     Existing FOLDA optimizer
     infer demands -> contract -> select groups and bases
            |
     =======+============================================= frozen boundary
            |
        Grouped program                 for each group g
        (ids, E, D, d, keep) ----------> Z = X E^T ; Y = Z D + d
            |                                     |
            |  fixed q, r, K and coefficients     |
            v                                     v
     Physical implementation             Static storage
     +------------------------------+    +----------------------------+
     | original library plan        |    | [r, K] or [K/32, r, 32]   |
     | NEON, 1/2 input rows         |<---| same FP64 bits for E, D, d |
     | SME2, 1/2 input rows         |    +----------------------------+
     | SME2 packed, 2/4/8 rows      |
     +--------------+---------------+
                    |  B*r <= 16 on M4 for the packed path
                    v
      FP32 X -> widen in registers -> accumulate -> reduce
                    -> restore outputs -> add bias -> FP32 Y
                    |
        unchanged suffix of the FX graph
                    |
         FP32 and FP64 validation
           pass /           \ fail
       specialized       original FX
```

上层已决定组内有 $q$ 个输出、$r$ 个要计算的方向，产生编码 $E\in\mathbb R^{r\times K}$、可选恢复矩阵 $D\in\mathbb R^{r\times q}$ 和偏置 $d$。下层只读取这些缓冲区和输出顺序。对直接计算组，$r=q$ 且 $D$ 为隐式恒等。每个物理实现的权重都逆打包后逐位比对；所有系数、读数数目、组边界及最终输出顺序保持一致。所有候选完成相同的线性读数和恢复。浮点加法顺序可能变化，因此仍需单独验证。

旧实现先扩展完整输入到 FP64，按已选计划调用矩阵乘法或逐行点积，再执行恢复、偏置与连续输出转换。新实现按小块加载 FP32 输入，在寄存器内扩展至 FP64。NEON 为 Arm 的常规向量指令，SME2 使用矩阵累加寄存器 ZA。窄投影沿 K 维展开，每个输入行和读数对应四个八通道向量，使用 `fmla za.d[..., vgx4]`，最后做水平归约。每次处理 $B$ 行需要 $Br$ 个累加组，在本机最多 16 组。每个输入块的 $r$ 个权重片段连续存放。输入读取、FP64 累加、恢复和偏置在一次原生调用内完成，每组一次调用。对 $128\times4096$ 的输入，省掉一次 4 MiB 的 FP64 输入临时张量。额外的权重打包位于准备阶段。没有测量整个进程的峰值内存。

这个接口让上层的 $r$ 直接决定可用行块和权重形状，不再读取原始投影或做第二次秩分解。当前固定策略限冻结、连续、单输入、确定性的 CPU FP32 推理，组内至多六个读数，输入行数为偶数，K 是 32 的倍数。部署需保持测量形状。未满足打包条件时返回传入的旧计划和 `unchanged`，它仍需原有验证。数值校验未通过时返回优化前的原始 FX 图和 `rejected`。样本验证不保证所有未来输入均满足阈值。

```python
from folda.readout_fixed import FixedKernels, refine
from folda.readout_tuning import refine_m4

# gm is the original graph. plan is the already selected FOLDA schedule.
# graph is the result of compile_demands(gm), search its ReadoutSearch.
with torch.inference_mode():
    graph.folda_statistics = search.build(plan)
    kernels = FixedKernels("fixed.dylib")
    fast, info = refine_m4(graph, validation, gm, kernels=kernels)
    # Optional measured policy on a separate pilot of the same shape.
    tuned, log = refine(graph, pilot, validation, gm, kernels=kernels)
```

## 锁定原版计划的重放

完整前向时间单位为微秒。高层计划来自[论文归档](../../paper/data/main.jsonl)，同一批测量包含旧程序。CPU 列从原程序与 NEON 中校准选择。普通布局列再开放逐行存储的 SME2 内核。全候选列另开放打包内核。候选集合依次扩展，不能将各列相对全候选的加速比相乘。

| 图 | M × K | q / r | 原程序 | CPU | 普通布局 | 全候选 | 原程序 / 全候选 |
|---|---|---|---:|---:|---:|---:|---:|
| small | 32 × 1024 | 4 / 2 | 27.500 | 16.458 | 16.458 | 15.417 | 1.784× |
| wide | 128 × 4096 | 4 / 2 | 89.750 | 62.333 | 52.333 | 45.292 | 1.982× |
| tall | 256 × 2048 | 4 / 2 | 90.333 | 60.000 | 60.000 | 48.125 | 1.877× |
| triple | 192 × 3072 | 6 / 3 | 109.375 | 82.709 | 75.250 | 58.792 | 1.860× |
| mixed | 128 × 4096 | 4 / 2 | 89.500 | 62.292 | 52.500 | 45.083 | 1.985× |
| scale | 128 × 4096 | 4 / 1 | 75.458 | 49.583 | 43.000 | 38.250 | 1.973× |
| full | 128 × 4096 | 4 / 4 | 110.625 | 94.125 | 58.792 | 55.916 | 1.978× |

- 原七图全部 35 条配对记录均加速。按种子分别汇总七图，几何平均为 1.909–1.936×。七图相对 CPU 候选为 1.340×，相对普通布局候选为 1.153×。full 无降秩且仍有 1.978×，说明这里主要考察原有计划的执行成本。该比值不能与历史论文中的其他基线比值相乘。
- 校准器选中事后最低时延 32/35 次。固定 `pack2` 达到 35/35 次。未观察到复杂调度优于这一简单策略。日志中的 `sme1`、`sme2` 均使用 SME2，数字代表每次处理的输入行数。打包候选 `pack2/4/8` 均使用 SME2。对 1–6 个读数的 12 个合法打包特化和通用核，134 次精确可表示的前向检查全部通过。另验证了两组乱序输出、奇数行保护及强抵消回退。
- 秩为 2、形状为 $128\times4096$，消费者数 2、3、4、6 时，相对各自原计划分别为 1.371×、1.933×、1.982×、1.982×。两个消费者时三个种子保留两个独立组，两个种子保留一个组，前者需两次原生调用。不能将趋势完全归因于消费者数量。
- [KernelBench 派生图](../kernelbench/derived.py) D51 的原方案为单组四个独立读数，保留其后缀。三种子完整前向中位数由 12.385 ms 降到 9.770 ms，**1.268×**。D18 三个种子的所有候选均未通过，最大 FP32 误差 $2.2984\times10^{-4}$，不报告收益。两图都不是原始题目。此实验不增加原始 Level 2 的多消费者覆盖。

## 固定策略复验与摊销

固定双行打包内核后使用三个新种子 19603、19609、19661。每张图的原计划在此前五个种子中一致。生成全新权重和输入，不再计时选核。独立验证输入用于校验，另一个输入用于正式测量。七图全部 21 个配对均加速，最大绝对误差 $1.714\times10^{-7}$，完整前向几何平均 **1.875×**。这是相同形状的新样本复验，不能外推至未见形状。

| 图 | 原程序 µs | 固定双行 µs | 加速 | 新增准备 ms | 收支平衡调用次数 |
|---|---:|---:|---:|---:|---:|
| small | 27.125 | 16.791 | 1.615× | 1.154 | 113 |
| wide | 93.667 | 48.583 | 1.928× | 2.233 | 50 |
| tall | 91.334 | 51.041 | 1.789× | 1.852 | 47 |
| triple | 109.500 | 59.042 | 1.855× | 2.746 | 54 |
| mixed | 93.667 | 48.375 | 1.936× | 1.944 | 43 |
| scale | 84.750 | 41.917 | 2.022× | 2.237 | 54 |
| full | 110.167 | 54.709 | 2.014× | 2.351 | 43 |

每个种子从已经生成的 FOLDA 程序开始，计入打包、构造新执行图、执行验证样本及原图 FP32 与 FP64 参考。旧程序已经完成的一次性成本双方共用。动态库预编译并已加载，未计进程冷启动。以 $P$ 表示新增准备成本，若 $t_{old}>t_{new}$，逐种子计算 $\lceil P/(t_{old}-t_{new})\rceil$，再取中位数。稳态未改善且准备成本为正则没有收支平衡点。校准策略的主表中 `added_ms` 只含候选构造与校准，`partial_break_even` 未含验证，不与此表混用。

## 仅改变权重寻址的对照

[对照代码](fixed_layout.py) 固定 $B=2$、相同计算与归约顺序、相同编译参数，切换同一份 C++ 源码的权重地址表达式，比较 $[r,K]$ 与 $[K/32,r,32]$。重新生成的打包汇编与主实验逐字节相同。七图按中位数汇总后，打包版本相对逐行版本为 1.101×，full 为 1.275×。但在 scale 中 $r=1$，两种顺序等价，时间仍为 38.000 和 35.417 µs，其中一个种子反向。这提示动态库位置、缓冲区地址或测量噪声可能影响小差异。本对照只给出两种实现的观测差，不能证明布局单独贡献 10.1%。在 $B=r=2$ 的汇编中还观察到为第二行重新加载权重，不能声称所有权重只加载一次。

## 协议与复算

Apple M4 Mac mini，24 GiB，macOS 26.4，4 个性能核，每性能核 L1D 128 KiB，性能核簇 L2 16 MiB，SME2 和 SME FP64 可用，流式向量宽度 512 位。Apple Clang 21.0.0，C++20 `-O3 -ffp-contract=off -fno-strict-aliasing -mcpu=apple-m4+sme-f64f64`，使用显式 FP64 融合乘加。Python 3.9.6，PyTorch 2.8.0。PyTorch、互操作、vecLib、OpenMP、OpenBLAS 均限制为单线程，macOS 自行调度和调频。没有绑定性能核，未读取能耗和缓存计数器。

先核对张量哈希、掩码、组索引、编码与解码位模式。种子 19417、19447、19469、19489、19501，派生图种子 127、331、659。独立输入校准预热 5 次，计时 21 次；正式测量预热 5 次，计时 25 次。每轮随机交错，各候选每种子取中位数，各图再跨种子取中位数，图间对时延比取几何平均。每次前向均含 Python/FX 调用、输出分配、恢复和未修改的后缀。计时前后每个候选均核对形状、类型、连续性、有限性，分别要求与原图 FP32、FP64 最大绝对误差严格小于 $10^{-4}$。原始数据包含 56 条锁定重放、21 条新样本、35 条布局对照，三批分开统计。

从仓库根目录在新的 M4 实验副本中运行，先按 [KernelBench 依赖和版本](../kernelbench/README.md)放好环境。将 `level2` 指向固定版本的 `KernelBench/level2` 源文件目录。保留仓库内 `paper/data/main.jsonl` 和 `results/kernelbench/derived.jsonl`。

```bash
export PYTHON=python3 PYTHONPATH="$PWD/compiler:$PWD/benchmarks/paper:$PWD/benchmarks/kernelbench"
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
bash benchmarks/demand_space/fixed.sh
"$PYTHON" -B benchmarks/demand_space/fixed_check.py fixed.dylib
mkdir holdout
for seed in 19603 19609 19661; do
    "$PYTHON" -Bu benchmarks/demand_space/fixed_holdout.py "$seed"
done
shasum -a 256 compiler/folda/readout_tuning.py benchmarks/demand_space/fixed_holdout.py holdout/*.json > holdout.sha256
bash benchmarks/demand_space/fixed_layout.sh
python3 -B benchmarks/demand_space/fixed_report.py
```

最后一条无参数命令复算仓库归档。[锁定计划](../../results/demand_space/fixed.jsonl)、[新样本](../../results/demand_space/fixed_holdout.jsonl)、[布局](../../results/demand_space/fixed_layout.jsonl)均保留逐轮计时。要从新实验导出，向 `fixed_report.py` 传入包含三个目录、汇编和校验和的实验根路径，它会写入该副本的结果目录。原始记录只保留张量哈希和误差，验证器不重新加载模型。

另见[改变局部表示的早期对照](tiles.md)，其中的真实 Qwen3 权重筛查与本页的算子延迟是独立证据。
