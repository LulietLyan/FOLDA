# FOLDA

**Fused Operator Lowering and Data Layout Optimization for Arm CPUs**

FOLDA 是一个面向 Arm CPU 的实验性编译框架，主要研究深度学习计算图中的算子融合、计算重写与数据布局优化。

编译器根据下游算子的需求确定需要保留的中间结果，结合设备校准数据选择布局和执行方式，减少重复计算和数据搬运。

当前算法见[语义需求、资源生命周期与自有 GEMM 计划](docs/algorithm.md)。Accelerate、OpenBLAS 和 MpGEMM 仅作为外部对照，FOLDA 主计划要求具备独立的 Arm 后端执行路径。

自托管路径在 Apple M4 上的编译、数值和动态依赖检查见[验证记录](results/native/self-hosted-m4-validation.md)。体积扫描的构建、计时和绘图见 [GEMM 体积实验](benchmarks/gemm/README.md)。

## 实验结果

| 实验 | 平台及结果 |
|---|---|
| GEMM 体积，\(M,N,K\in\{1,2,4,\ldots,16384\}\) | Apple M4，3375 点。FOLDA 相对单线程 Accelerate 的几何平均为 71.37%，同一次扫描的 MpGEMM 为 64.88%。\(N,K\ge 256\) 子体积上 FOLDA 为 119.76%。 |
| 多消费者投影 | Apple M4，在 7 个受控合成图上，共享计算相对独立计算的几何平均加速为 1.21×。 |
| KernelBench Level 2 | Apple M4，100 个原题中，33 个部分生成的程序通过数值校验，4 个未通过，63 个回退到框架执行。 |
| llama.cpp 预填充 | 相对上游实现，Apple M4 上的 Qwen3-4B 在 512 词元时加速 1.400×，鲲鹏上的 Qwen3-8B 在 157 词元时加速 1.047×。 |
| llama.cpp 生成请求 | Apple M4，Qwen3-4B 输入 512 个词元、贪心生成 16 个词元，复测耗时由 6.947 s 降至 5.914 s。 |
| 计算图变换 | 归一化投影实验中，相较于相同矩阵库执行原始计算图，Apple M4 和 Linux Arm 分别获得 5.12× 和 6.40× 加速。 |

上述结果来自不同实验路径，具体测试条件、数值校验和性能数据见 [实验结果](results/README.md)。

## 算法与实现

### 多消费者需求分析

FOLDA 在 PyTorch FX 图中检查冻结线性层的所有用途。从求和、均值等归约出发，沿加减、常量缩放等运算反向传播系数和偏置，得到每个消费者对投影结果的[线性需求](compiler/folda/demand.py)。若某条分支在归约前经过不支持的非线性运算，则保留原图。

以单个输入 $x$ 为例，将各消费者的需求按行组成矩阵 $A$。编译时可以把它们与投影权重合并。

$$
h=Wx+b,\qquad y=Ah+c=Px+d,\qquad P=AW,\quad d=Ab+c
$$

编译器对 $P$ 做[精确消元](compiler/folda/demand_space.py)，选出独立行 $P_J$，构造恢复矩阵 $R$，使 $P=RP_J$。例如，若第三行是前两行之和，只需计算前两个内积，相加即可恢复第三个，最后再加各自的偏置。

$$
z=P_Jx,\qquad y=Rz+d
$$

### 分组与执行计划

矩阵秩给出线性表示的最小维度，但计算更少的方向未必更快。恢复输出需要额外运算，矩阵内核也可能把不同宽度补齐到相同大小。

对共享输入、输出等宽的多个投影，FOLDA 还会检查整个权重矩阵之间的线性关系。[整图求解器](compiler/folda/graph_plan.py)比较不同分组、直接计算的分支数和 Arm 内核，允许多算部分分支来减少恢复开销。

设预计调用 $N$ 次。编译器用子集动态规划让每个分支恰好归入一组，在内存预算内最小化各组的预计总耗时。

$$
\min_{\mathcal G}\sum_{g\in\mathcal G}\left(\hat p_g+N\hat t_g\right)
$$

其中 $\hat p_g$ 是权重整理和打包等准备时间，$\hat t_g$ 是单次执行时间。各组常驻权重分别计入预算，串行执行的组共用一块按最大需求分配的临时空间。

### 注意力分块与布局

在因果注意力中，不同查询块需要同一组键和值（K、V）的不同长度前缀。逐块打包会重复整理前缀中的数据。FOLDA 可以在组内一次打包 K、V，各块按需读取，仍按每行的因果范围计算 Softmax。

小块可以减少多算的注意力分数，却会增加内核调用和同步次数。对每种布局和执行方式，[分块求解器](compiler/folda/row_range.py)在所有合法行边界上寻找最低成本切分，允许各块高度不同。

$$
D(0)=0,\qquad D(j)=\min_{0\le i<j,\ (j-i)w_j\le S}\{D(i)+C(i,j)\}
$$

这里 $D(j)$ 是前 $j$ 行的最低预计成本，$C(i,j)$ 是处理行区间 $[i,j)$ 的成本。块高乘以对齐后的键宽 $w_j$ 不能超过分数缓冲区容量 $S$。在键宽相同的区间内，求解器按行号对内核块高取余分组，用滑动窗口维护各组最小值，避免逐一枚举所有区间。

[布局成本模型](compiler/folda/row_layout.py)综合矩阵补齐、数据搬运和线程并发，比较逐块打包与跨块复用、同步与流水执行。流水方式允许 CPU 计算上一块的 Softmax 时，SME 同时计算下一块的注意力分数。设备离线校准后，无需试跑目标提示或在模型内部校准。

### GEMM 选择与执行

稠密 GEMM 由 FOLDA 自有数据流执行。`folda_pack` 绑定不可变 B，同时保存调用方原始 B。`folda_choose_schedule_ex` 在 packed 矩形、packed GEMV 和 live 行主序候选中，用同一物理价格选出 worker、SME 数、调度轴和 K-block。`folda_execute_auto` 复用绑定计划上的调度缓存。

每个候选的价格为

$$
T=\max(T_{\mathrm{compute}},T_{\mathrm{DRAM}},T_{\mathrm{chain}})+T_{\mathrm{launch}}+T_{\mathrm{stream}}+T_{K}+T_{\mathrm{contention}}+T_{\mathrm{pack}}+T_{\mathrm{wake}}
$$

SME、NEON、GEMV 和 live 使用各自的计算峰值，DRAM 屋顶共享 compulsory 工作集 \(Q=A+B+C\)。饱和团队规模随工作集连续变化。额外 worker 支付竞争代价和团队唤醒。packed 路径支付 A 面板整理；live 路径直接读取行主序操作数，并且只作为串行候选。完整定义见 [当前算法](docs/algorithm.md)。

### 原生执行与验证

投影优化与注意力调度使用独立的编译入口。Arm 后端支持 NEON、SVE 和 SME 系列指令，根据设备能力和运行时向量长度选择原生内核。求解器的最优性限于给定候选和代价模型，实际性能通过独立计时检验。主生成路径默认使用自有后端。

投影图在验证样本上分别与 FP32 原图和 FP64 参考比较，最大绝对误差均须小于 $10^{-4}$。共享方案未通过时，整图求解器重新选择独立计算方案并再次验证。

## 实验与评测

### KernelBench

在固定版本的 Level 2 原题上测量完整前向时间。部分生成的程序须同时通过单精度和双精度参考校验。另行开展的[多消费者需求审计](results/kernelbench/demands.csv)仅在第 18、51 题匹配到单个归约，100 个原题均不适用联合投影。

- [逐项性能数据](results/kernelbench/level2.csv)
- [分组统计](results/kernelbench/level2-groups.csv)
- [数值失败记录](results/kernelbench/level2-failures.csv)
- [评测方法](benchmarks/kernelbench/README.md)

### llama.cpp

FOLDA 在 Qwen3-4B 和 Qwen3-8B 中均替换了全部 36 层的预填充注意力。原生注意力不调用 BLAS，其余节点和逐词解码沿用上游实现。

M4 上测试了 128、157、311、512 四种输入长度。每个长度比较 11 至 13 个原生方案，自动方案比当轮实测最快方案慢 0.011% 至 0.611%。512 词元时，相对固定同步分块，预填充时间缩短 0.62%。另在 128 和 512 词元下复测生成请求，输出词元均与上游一致。

鲲鹏上的 8B 模型仅比较了 157 词元下的两种布局。自动选择的跨块复用方案比相同分块的原布局慢 0.53%。

详见[注意力实验与复现](benchmarks/native/transfer.md)、[整模型数据](results/native/transfer-model.csv)和[分阶段服务测试](benchmarks/pipeline/README.md)。

### 跨平台测试

两台设备使用同一套注意力求解算法，各用 48 个测量点拟合执行成本。在鲲鹏 397 词元的[单层复测](results/native/transfer-repeat.csv)中，默认方案比实测最快方案慢 24.28%，改用等高分块后慢 32.07%。

计算图变换实验在各设备上使用相同矩阵库对照原图和改写后的程序。详见 [M4 实验结果](results/forms/M4-summary.csv) 和 [Linux Arm 实验结果](results/forms/Linux-summary.csv)。

## 快速开始

### 环境要求

- Python 3.10 或更高版本。
- 完整测试需要 NumPy 和 PyTorch。
- 原生执行需要支持目标 Arm 指令集的 C++ 编译器，库对照实验另需 Accelerate 或 OpenBLAS。

Python 代码生成和公开实验数据复算可以在 x86 或 Arm 平台上进行。实际运行生成的原生代码需要满足相应的目标平台要求。

### 运行测试

在仓库根目录按需运行以下命令。

```bash
# 仅复算公开实验数据，使用 Python 标准库
python3 -B results/verify.py

# 复算当前 GEMM 体积汇总
python3 -B benchmarks/gemm/summarize.py

# 运行计划器测试
PYTHONPATH=compiler python3 -B -m unittest compiler.tests.test_gemm_plan compiler.tests.test_fused_plan

# 运行全部测试并复算公开数据
python3 -B benchmarks/check.py
```

GEMM 体积扫描必须在 Apple M4 上构建和计时。命令见 [benchmarks/gemm/README.md](benchmarks/gemm/README.md)。

### 生成代码

```bash
PYTHONPATH=compiler python3 -B -m folda \
    examples/attention.json output/attention

PYTHONPATH=compiler python3 -B -m folda \
    examples/mixed.json output/mixed
```

生成目录包含 `functions.inc` 和 `metadata.json`，分别保存生成的 C++ 函数及执行计划。

## 项目结构

| 目录 | 说明 |
|---|---|
| `compiler/` | 编译器实现，包括计算图分析、变换及 Arm 原生代码生成。 |
| `docs/` | 当前算法说明。 |
| `examples/` | JSON 格式的计算图输入示例。 |
| `benchmarks/` | 各项实验的构建、测试与评测程序。 |
| `results/` | 实验数据、性能对照、数值校验及可视化结果。 |
| [paper/](paper/README.md) | 论文材料、图表与数据。 |
| `output/` | 本地代码生成结果，不纳入版本控制。 |
| `experiments/` | 历史实验文件，不纳入版本控制。 |

## 相关文档

- [当前算法](docs/algorithm.md)
- [编译器实现](compiler/README.md)
- [GEMM 体积实验](benchmarks/gemm/README.md)
- [计算表示搜索](benchmarks/forms/README.md)
- [原生算子与调度](benchmarks/native/README.md)
- [实验复现](benchmarks/README.md)
- [完整实验数据](results/README.md)

## License

本项目采用 MIT License。详见 [LICENSE](LICENSE)。

第三方代码及其许可证信息见 [NOTICE](compiler/NOTICE.md)。KernelBench 使用的许可证见 [LICENSE.KernelBench](benchmarks/kernelbench/LICENSE.KernelBench)。
