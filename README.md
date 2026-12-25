# FOLDA

**Fused Operator Lowering and Data Layout Optimization for Arm CPUs**

FOLDA 是一个面向 Arm CPU 的实验性编译框架，主要研究深度学习计算图中的算子融合、计算重写与数据布局优化。

编译器根据下游算子的需求确定需要保留的中间结果，结合设备校准数据选择布局和执行方式，减少重复计算和数据搬运。

矩阵乘法使用 FOLDA 的 SME、NEON、GEMV 和行主序内核。Accelerate、OpenBLAS 和 MpGEMM 只用于对照实验。

体积扫描的构建、计时和绘图见 [GEMM 体积实验](experiments/gemm/README.md)。

## 实验结果

| 实验 | 平台及结果 |
|---|---|
| GEMM 体积，\(M,N,K\in\{1,2,4,\ldots,16384\}\) | Apple M4，3375 点。Accelerate 使用 `BLAS_THREADING_MULTI_THREADED`。FOLDA 相对 Accelerate 的几何平均为 70.04%，同一次扫描的 MpGEMM `dispatch_row_sgemm` 为 57.45%。\(N,K\ge 256\) 子体积上 FOLDA 为 112.65%。 |
| 多消费者投影 | Apple M4，在 7 个受控合成图上，共享计算相对独立计算的几何平均加速为 1.21×。 |
| KernelBench Level 2 | Apple M4，100 个原题中，33 个部分生成的程序通过数值校验，4 个未通过，63 个回退到框架执行。 |
| llama.cpp 预填充 | 相对上游实现，Apple M4 上的 Qwen3-4B 在 512 词元时加速 1.400×，鲲鹏上的 Qwen3-8B 在 157 词元时加速 1.047×。 |
| llama.cpp 生成请求 | Apple M4，Qwen3-4B 输入 512 个词元、贪心生成 16 个词元，复测耗时由 6.947 s 降至 5.914 s。 |
| 计算图变换 | 归一化投影实验中，相较于相同矩阵库执行原始计算图，Apple M4 和 Linux Arm 分别获得 5.12× 和 6.40× 加速。 |
| FP16 融合算子 | Apple M4，12 个构造低秩图，词元数 32/64/128/512。数据和相对性能图见 [融合数据](data/fusion/) 与 [融合图](figures/fusion/)。 |
| Qwen3-8B FP16 推理 | Apple M4，CPU，4 线程。对照为 PyTorch、torch.compile 和 llama.cpp。测量保存在 [推理数据](data/inference/)，图见 [推理图](figures/inference/)。 |

上述结果来自不同实验路径，具体测试条件、数值校验和性能数据见 [实验数据](data/README.md)。当前采纳的图表在 [figures/](figures/)。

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

图改写只改变还要计算的线性映射。标量读数若独立方向数为 \(r\)、消费者数为 \(q\)，计算形状是 \((M,r,K)\)，恢复形状是 \((M,q,r)\)。这两次乘法共用中间结果 \(z\)：它是前一次的输出，也是后一次的输入。\(z\) 不超过标定 cache 时，它离开两次乘法的必须 DRAM 字节 \(Q\)。

等宽投影头组成一条数据流。分组有 \(q\) 个头、每头 \(d\) 维、计算宽度 \(w\)、解码器 \(R\in\mathbb{R}^{q\times w}\)：

$$
Z=X W_J,\qquad
Y_h=\sum_{j=1}^{w} R_{hj} Z_j+b_h.
$$

中间张量 \(|Z|=4Mwd\)。\(\rho(Z)=1\) 表示 \(|Z|\) 不超过标定 cache，此时 \(Z\) 离开这条数据流的 DRAM 工作集。图路径的 arena 为每个 worker 保留私有 A 面板。执行方案 \(p=(p_w,a)\) 的 A 打包字节为

$$
B_{\mathrm{packA}}(p)=
\begin{cases}
4\lceil M/W\rceil WK, & a=2,\\
4\lceil M/W\rceil\lceil N/W\rceil WK, & a=5.
\end{cases}
$$

axis 2 按行面板分工，A 整理一遍。axis 5 上每个 worker 只保留一块私有 A 面板，每换一个 N 面板就重新打包全部行面板，因此打包次数等于输出 tile 数。乘法段的必须字节为 \(Q_{\mathrm{mul}}=A+B+(1-\rho)|Z|\)，价格仍用下面的 GEMM 公式，其中 \(T_{\mathrm{pack}}\) 按 \(B_{\mathrm{packA}}\) 计算。

恢复按块解码计价。头 \(h\) 的非零系数个数为 \(\tau_h\)，\(\tau=\sum_h\tau_h\)。恒等恢复发出 \(Mqd\) 次加偏置，其余恢复发出 \(2Md\tau\) 次乘加。恢复峰值取 NEON 峰值。axis 2 在一行面板写完后由该 worker 恢复，\(p_{\mathrm{dec}}=p_w\)；axis 5 在乘法汇合后恢复全部行，\(p_{\mathrm{dec}}=1\)。

$$
T_{\mathrm{dec}}=\frac{F_{\mathrm{dec}}}{P_{\mathrm{NEON}}\,p_{\mathrm{dec}}}+\frac{(1-\rho)|Z|+|Y|}{B_{\mathrm{mem}}}.
$$

一组在方案 \(p\) 下的单次价格为 \(T(G,p)=T_{\mathrm{mul}}(G,p)+T_{\mathrm{dec}}(G,p)\)。准备时间仍是权重打包。\(\hat t_G=\min_p T(G,p)\)，运行时执行同一个最小方案。求解器比较完整宽度与“降维加恢复”，并把 \(\hat p_g+N\hat t_g\) 代入上面的分组目标。

### 注意力分块与布局

在因果注意力中，不同查询块需要同一组键和值（K、V）的不同长度前缀。逐块打包会重复整理前缀中的数据。FOLDA 可以在组内一次打包 K、V，各块按需读取，仍按每行的因果范围计算 Softmax。

小块可以减少多算的注意力分数，却会增加内核调用和同步次数。对每种布局和执行方式，[分块求解器](compiler/folda/row_range.py)在所有合法行边界上寻找最低成本切分，允许各块高度不同。

$$
D(0)=0,\qquad D(j)=\min_{0\le i<j,\ (j-i)w_j\le S}\{D(i)+C(i,j)\}
$$

这里 $D(j)$ 是前 $j$ 行的最低预计成本，$C(i,j)$ 是处理行区间 $[i,j)$ 的成本。块高乘以对齐后的键宽 $w_j$ 不能超过分数缓冲区容量 $S$。在键宽相同的区间内，求解器按行号对内核块高取余分组，用滑动窗口维护各组最小值，避免逐一枚举所有区间。

[布局成本模型](compiler/folda/row_layout.py)综合矩阵补齐、数据搬运和线程并发，比较逐块打包与跨块复用、同步与流水执行。流水方式允许 CPU 计算上一块的 Softmax 时，SME 同时计算下一块的注意力分数。设备离线校准后，无需试跑目标提示或在模型内部校准。

### GEMM 模型与调度

稠密 GEMM 计算 \(C=\alpha AB+\beta C\)。`folda_pack` 把不可变的 B 整理成宽度 \(W=\max(8,2L)\) 的面板，并保留调用方原始 B。Apple M4 的流式 FP32 向量长度为 \(L=16\)，因此 \(W=32\)。选择器 `folda_choose_schedule_ex` 枚举合法候选，`folda_execute_auto` 执行代价最低的调度；同一绑定计划在相同 worker 预算下复用该调度。

候选包括四类。

1. 面板矩形路径。A 整理成 32 宽面板。SME 对有效矩形激活 \(1\times 1\)、\(1\times 2\)、\(2\times 1\) 或 \(2\times 2\) 个 ZA tile；没有 SME 时走同一面板上的 NEON 内核。尾块只写有效元素。
2. 面板 GEMV。仅当 \(M=1\) 或 \(N=1\)。\(M=1\) 把 A 收成紧凑 \(K\) 向量，worker 沿 \(N\) 切开；\(N=1\) 保留面板 A，worker 沿 \(M\) 切开。
3. 行主序路径。仅当 \(N>1\)。直接读取调用方 A 和原始 B，按 4 行以及 8 宽、4 宽、标量余数写回有效矩形。该路径只使用一个 worker。
4. 私有 K 分块。当一个 tile 面板超过 512 KiB 时，可以把 \(K\) 切成 1024 的私有块，在私有累加器中归约后再写回。

每个候选使用同一价格

$$
T=\max(T_{\mathrm{compute}},T_{\mathrm{DRAM}},T_{\mathrm{chain}})+T_{\mathrm{launch}}+T_{\mathrm{stream}}+T_{K}+T_{\mathrm{contention}}+T_{\mathrm{pack}}+T_{\mathrm{wake}}.
$$

计算项按内核实际发出的工作量计价。SME 边按活动 ZA 拓扑发出 \(2 r_g c_g L^{2} K\)；NEON 按补齐后的 \(W\times W\) tile 计价；GEMV 按 \(2MNK\) 计价；行主序路径按 4×8、4×4 和标量余数计价。SME、NEON、GEMV 和行主序使用各自的计算峰值。

DRAM 项使用必须经过内存的字节

$$
Q=A+B+C.
$$

\(M=1\) 的 GEMV 把 A 收成紧凑 \(K\) 向量。循环顺序改变复用次数，\(Q\) 保持不变。饱和 worker 数随工作集连续变化：

$$
\phi(Q)=\bigl(1+(Q/Q_{1/2})^{\alpha}\bigr)^{-1},\qquad
p_{\mathrm{sat}}(Q)=p_{\mathrm{DRAM}}+(p_{\mathrm{core}}-p_{\mathrm{DRAM}})\phi(Q).
$$

小工作集保留核峰值，大工作集收到共享 DRAM 峰值。超过 \(p_{\mathrm{sat}}(Q)\) 的 worker 按已达到的屋顶支付竞争代价。每个额外 worker 再支付一次唤醒与汇合，因此短计算留在单核上，除非并行节省超过该代价。

面板超过 cache 时，计算屋顶计入溢出停顿；跨面板复用按 \(\sqrt{\mathrm{visits}-1}\) 增加停顿。面板路径支付 A 整理；\(M=1\) GEMV 只整理紧凑 \(K\) 向量；行主序路径不整理面板。行主序峰值随实际行列宽度收缩：

$$
P_{\mathrm{live}}(M,N)=P_{\mathrm{live}}^{0}\cdot\frac{\min(4,M)}{4}\cdot\frac{w(N)}{8},
$$

其中 \(N\ge 8\) 时 \(w=8\)，\(4\le N<8\) 时 \(w=4\)，否则 \(w=1\)。\(N=1\) 不能沿 \(N\) 向量化，因此留在 GEMV 或矩形候选中。GEMV 另计归约链：\(M=1\) 较短，\(N=1\) 较长。

当前 M4 参数为：SME 2500 FLOP/ns，NEON 600 FLOP/ns，GEMV 与行主序基峰值 80 FLOP/ns，带宽 120 B/ns，\(Q_{1/2}=450\) MiB，\(\alpha=3.5\)，\(p_{\mathrm{DRAM}}=3.75\)，\(p_{\mathrm{core}}=8\)，竞争系数 0.20，复用停顿 0.005，A 整理 0.03 ns/byte，SME streaming \(80p\) ns，额外 worker 唤醒 1500 ns，GEMV 链分别为 0.15 ns（\(M=1\)）和 4.0 ns（\(N=1\)）。替换这些参数不改变候选集合。

体积实验的 worker 预算为 10。实现见 [`gemm.cpp`](compiler/folda/gemm.cpp)、[`gemm_sme.cpp`](compiler/folda/gemm_sme.cpp) 和 [`gemm_plan.py`](compiler/folda/gemm_plan.py)。图上的投影头由 [`price.py`](compiler/folda/price.py) 按 \(T(G,p)\) 估值，并选出与 arena 执行相同的方案。

### 原生执行与验证

投影优化与注意力调度使用独立的编译入口。Arm 后端支持 NEON、SVE 和 SME 系列指令，根据设备能力和运行时向量长度选择内核。求解器的最优性限于给定候选和代价模型，实际性能通过独立计时检验。

投影图在验证样本上分别与 FP32 原图和 FP64 参考比较，最大绝对误差均须小于 $10^{-4}$。共享方案未通过时，整图求解器重新选择独立计算方案并再次验证。

## 实验与评测

### KernelBench

在固定版本的 Level 2 原题上测量完整前向时间。部分生成的程序须同时通过单精度和双精度参考校验。另行开展的[多消费者需求审计](data/kernelbench/demands.csv)仅在第 18、51 题匹配到单个归约，100 个原题均不适用联合投影。

- [逐项性能数据](data/kernelbench/level2.csv)
- [分组统计](data/kernelbench/level2-groups.csv)
- [数值失败记录](data/kernelbench/level2-failures.csv)
- [评测方法](experiments/kernelbench/README.md)

### llama.cpp

FOLDA 在 Qwen3-4B 和 Qwen3-8B 中均替换了全部 36 层的预填充注意力。原生注意力不调用 BLAS，其余节点和逐词解码沿用上游实现。

M4 上测试了 128、157、311、512 四种输入长度。每个长度比较 11 至 13 个原生方案，自动方案比当轮实测最快方案慢 0.011% 至 0.611%。512 词元时，相对固定同步分块，预填充时间缩短 0.62%。另在 128 和 512 词元下复测生成请求，输出词元均与上游一致。

鲲鹏上的 8B 模型仅比较了 157 词元下的两种布局。自动选择的跨块复用方案比相同分块的原布局慢 0.53%。

详见[注意力实验与复现](experiments/native/transfer.md)、[整模型数据](data/native/transfer-model.csv)和[分阶段服务测试](experiments/pipeline/README.md)。

### 跨平台测试

两台设备使用同一套注意力求解算法，各用 48 个测量点拟合执行成本。在鲲鹏 397 词元的[单层复测](data/native/transfer-repeat.csv)中，默认方案比实测最快方案慢 24.28%，改用等高分块后慢 32.07%。

计算图变换实验在各设备上使用相同矩阵库对照原图和改写后的程序。详见 [M4 实验结果](data/forms/M4-summary.csv) 和 [Linux Arm 实验结果](data/forms/Linux-summary.csv)。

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
python3 -B data/verify.py

# 复算当前 GEMM 体积汇总
python3 -B experiments/gemm/summarize.py

# 运行计划器测试
PYTHONPATH=compiler python3 -B -m unittest compiler.tests.test_gemm_plan compiler.tests.test_fused_plan compiler.tests.test_price

# 运行全部测试并复算公开数据
python3 -B experiments/check.py
```

GEMM 体积扫描必须在 Apple M4 上构建和计时。命令见 [experiments/gemm/README.md](experiments/gemm/README.md)。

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
| `compiler/` | FOLDA 项目本身：计算图分析、变换及 Arm 原生代码生成。 |
| `examples/` | JSON 格式的计算图输入示例。 |
| `experiments/` | 已采纳实验的构建、测量、复算与绘图程序。 |
| `data/` | 已采纳实验保存的测量、校验记录和汇总表。 |
| `figures/` | 已采纳实验导出的图表。 |
| `output/` | 本地代码生成结果，不纳入版本控制。 |
| `fusion/` | 本地融合测量的临时构建与日志，不纳入版本控制。 |

## 相关文档

- [编译器实现](compiler/README.md)
- [GEMM 体积实验](experiments/gemm/README.md)
- [计算表示搜索](experiments/forms/README.md)
- [原生算子与调度](experiments/native/README.md)
- [实验复现](experiments/README.md)
- [完整实验数据](data/README.md)
- [图表产物](figures/)

## License

本项目采用 MIT License。详见 [LICENSE](LICENSE)。
