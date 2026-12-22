# FOLDA 当前算法

FOLDA 处理静态推理计算图。语义层保持算子含义，需求层确定中间张量必须交付的独立信息，计划层在合法候选中选择内核、布局、面板生命周期、线程和执行顺序，资源层用同一套价格判断可行性与代价。Accelerate、OpenBLAS 和 MpGEMM 只作为外部对照。主计划必须在不加载这些库时仍能完成正确执行。

GEMM 位于计划层。它接受已经确定的逻辑矩阵，输出 FOLDA 自有候选。优化 GEMM 不改变需求空间，也不改变非 GEMM 算子的语义。

## 1. 语义保持与需求空间

对每个候选实现 \(p_v\)，若存在布局解码器 \(D_v\)，使得对所有合法输入

\[
D_v\bigl(\llbracket p_v\rrbracket(x_v)\bigr)=f_v(x_v;\theta_v)
\]

或满足规定的 FP32 误差界，则该实现语义保持。图计划只有在每个替换区域满足该条件、并且区域之间保持原依赖时，才保持整图语义。

在图切口 \(h\in\mathbb R^n\) 处，消费者需要 \(F(h)\)，并已能获得旁路读数 \(Sh\)。新增线性读数为 \(Eh\) 时，需求空间为

\[
\mathcal U(F\mid S)
=
\operatorname{span}\Bigl(\bigcup_h\operatorname{row}(J_F(h))\Bigr)
\bmod\operatorname{row}(S).
\]

允许线性读数、任意解码和全空间输入时，新增读数的最小数目是

\[
r_*=\operatorname{rank}\begin{bmatrix}S\\R\end{bmatrix}-\operatorname{rank}(S).
\]

这一层只回答信息需求。矩阵内核、尾块、打包和线程由计划层继续选择。对共享输入、输出等宽的多个投影，整图求解器还可以比较分组、直接计算的分支数和恢复开销，在内存预算内最小化准备时间与重复执行时间。

## 2. 候选合同

每个候选声明统一合同

\[
K=(I,O,L,V,A,W,P,T,E,C),
\]

分别表示输入输出布局、逻辑形状与有效边界、数据类型与累加语义、设备能力、工作区、准备、稳态事件、误差条件和生命周期。稠密 GEMM、GEMV、注意力分块和逐元素融合都是该合同的实例。尾块策略 `padded`、`predicated`、`gemv` 和 live 行主序都是合法能力，计划器按价格选择。

Armv9 上的 SME 能力至少记录 NEON、SVE、SME、流式 FP32 lane 数 \(L\)、ZA tile 数和核心预算。FOLDA 外积使用四个 ZA tile，完整块为 \(2L\times 2L\)。Apple M4 上 \(L=16\)，完整块为 \(32\times 32\)。有效矩形按活动 ZA 拓扑激活 \(1\times 1\)、\(1\times 2\)、\(2\times 1\) 或 \(2\times 2\)。没有 SME 或 F32F32 外积能力时，候选保持相同 tile 与面板顺序，转入 FOLDA 自有 NEON 或标量路径。

## 3. 生命周期与资源代数

每个中间对象 \(z\) 有存活区间 \(\lambda(z)=[b_z,e_z)\) 和大小 \(s_z\)。峰值空间为

\[
M(\Pi)=\max_t\sum_{z:t\in\lambda(z)}s_z.
\]

冻结的 B 面板可以跨越多次调用，准备成本只计一次，常驻空间计入 bank。A 面板通常只在一次调用或一个 worker 任务内存活，计入 arena。计划资源向量

\[
\rho(p)=(P,T,B,A,Q,E)
\]

按顺序组合取时间和常驻空间相加、临时空间取最大；按并行组合取准备与空间相加、运行时间取最大。融合候选还可以按共享生命周期中节省的字节，用带宽把节省换成形状相关的稳态收益。

融合链上，同一 `pack_key` 只准备一次。布局不一致时支付转换成本。连续属于同一融合组的候选获得后一候选的启动节省。外部库候选默认不进入主计划。

## 4. GEMM 数据流

一次稠密 GEMM 计算 \(C=\alpha AB+\beta C\)。计划先绑定不可变的 B：`folda_pack` 把 B 整理成 \([N_{\mathrm{panel}},K,W]\) 面板，并同时保存调用方原始 B，供 live 路径读取。打包后的执行入口是 `folda_execute_auto`。

面板宽度 \(W=\max(8,2L)\)。M4 上 \(W=32\)。候选分成四类物理路径。

1. **Packed rectangular。** A 整理成 32 宽面板。SME worker 使用谓词 ZA 外积，NEON worker 使用同一面板上的向量微内核。尾块只写有效矩形。
2. **Packed GEMV。** 仅当 \(M=1\) 或 \(N=1\)。\(M=1\) 把 A 收成紧凑 K 向量，worker 沿 N 面板切开。\(N=1\) 保留 packed A，worker 沿 M 面板切开。GEMV 不进入 SME streaming mode。
3. **Live row-major。** 仅当 \(N>1\)。直接读取调用方 A 和计划绑定的原始 B，按有效矩形写回 C，不做 32 宽补零。微内核按 4 行展开，N 方向走 8 宽、4 宽和标量余数。选择器把 live 限制为串行直接路径；并行工作留在 packed 面板团队上。
4. **Private K-block。** 当一个 tile 面板超过 cache 先验时，worker 可以把 K 切成私有块，在私有累加器中归约后再写回输出 tile。K-block 只有在节省的停顿高于额外归约发射时才会胜出。

绑定后的计划缓存已选调度。后续 `folda_execute_auto` 在相同 worker 预算和 lifecycle 下复用该缓存，不再重枚举候选。编译器自有入口 `self_mm` 用有界 B 指针缓存把冻结权重生命周期落实为一次打包。

### 4.1 调度轴

| axis | 含义 |
|---|---|
| 0 / 1 | 无 SME 时的行序或列序矩形遍历 |
| 2 | 按行面板分配 worker，B 在该行面板内复用 |
| 3 | 共享 tile 队列 |
| 5 | 按 N 面板分配 worker，B 驻留 |
| 6 | packed GEMV |
| 7 | live 行主序 |

原生选择器当前枚举 GEMV、live，以及 axis 2 / 5 上的 SME 或 NEON 团队；没有 SME 时再枚举 axis 0 / 3。`matrix` 记录前若干 SME worker。体积实验的 worker 预算为 10。

## 5. 统一价格

每个合法候选使用同一公式

\[
T=\max(T_{\mathrm{compute}},T_{\mathrm{DRAM}},T_{\mathrm{chain}})
  +T_{\mathrm{launch}}+T_{\mathrm{stream}}+T_{K}+T_{\mathrm{contention}}
  +T_{\mathrm{pack}}+T_{\mathrm{wake}}.
\]

计算、DRAM 和 GEMV 归约链竞争同一稳态区间，因此取最大。启动、streaming、K-block、竞争、打包和团队唤醒是加性项。

### 5.1 发出的工作量

价格使用内核实际发出的工作，而不是语义 FLOP。

- SME 谓词边按活动 ZA 拓扑发出 \(2\cdot r_g\cdot c_g\cdot L\cdot L\cdot K\)。\(1\times 32\) 边在每步归约上发出两组 \(16\times 16\) 外积。
- NEON 矩形按补齐后的 \(W\times W\) tile 计价。
- packed GEMV 按语义 \(2MNK\) 计价，并使用独立 GEMV 峰值。
- live 按 4×8、4×4 和标量余数的实际微内核流计价。

### 5.2 多计算天花板与共享 DRAM

SME、NEON、GEMV 和 live 使用各自的计算峰值。DRAM 屋顶共享，compulsory 工作集为

\[
Q=A+B+C.
\]

\(M=1\) 的 GEMV 把 A 收成紧凑 K 向量。循环顺序改变复用次数，compulsory 字节保持不变。live 路径的 \(Q\) 使用调用方行主序的唯一字节，不计 packed 补零。

饱和团队规模由工作集连续给出：

\[
\phi(Q)=\bigl(1+(Q/Q_{1/2})^{\alpha}\bigr)^{-1},
\qquad
p_{\mathrm{sat}}(Q)=p_{\mathrm{DRAM}}+(p_{\mathrm{core}}-p_{\mathrm{DRAM}})\phi(Q).
\]

小工作集保留核屋顶，大工作集收到共享 DRAM 屋顶。超过 \(p_{\mathrm{sat}}(Q)\) 的 worker 按已达到的屋顶支付竞争代价。每个额外 worker 还支付一次团队唤醒与汇合。短工作因此留在单核上，除非节省的屋顶高于该团队代价。

### 5.3 缓存停顿、打包与 live 峰值

一个 tile 面板超过 cache 先验时，计算屋顶计入溢出停顿。跨面板复用次数进入同一计算屋顶，停顿随 \(\sqrt{\mathrm{visits}-1}\) 增长。packed 路径支付 A 面板整理字节；\(M=1\) GEMV 只支付紧凑 K 向量。live 路径支付零打包。live 峰值随实际行列拓扑收缩：

\[
P_{\mathrm{live}}(M,N)=P_{\mathrm{live}}^0\cdot\frac{\min(4,M)}{4}\cdot\frac{w(N)}{8},
\]

其中 \(w(N)=8\) 当 \(N\ge 8\)，\(w(N)=4\) 当 \(4\le N<8\)，否则为 1。\(N=1\) 时 live 微内核无法沿 N 向量化，该形状留在 packed GEMV 或矩形候选中。

packed GEMV 另加归约链项。\(M=1\) 把一个标量广播到宽累加器组，链较短。\(N=1\) 按列更新，K 向依赖更长，因此同一价格可以把较高的 \(N=1\) 留在矩形路径。

### 5.4 M4 剖面参数

当前原生先验是编译期常数。替换这些价格不改变候选集合或执行合同。

| 参数 | 值 |
|---|---|
| SME 峰值 | 2500 FLOP/ns |
| NEON 峰值 | 600 FLOP/ns |
| GEMV / live 基峰值 | 80 FLOP/ns |
| DRAM 带宽 | 120 B/ns |
| cache 先验 | 512 KiB |
| \(Q_{1/2}\) | 450 MiB |
| \(\alpha\) | 3.5 |
| \(p_{\mathrm{DRAM}}\) | 3.75 |
| \(p_{\mathrm{core}}\) | 8 |
| 竞争系数 \(\kappa\) | 0.20 |
| 复用停顿 \(\nu\) | 0.005 |
| A 打包 | 0.03 ns/byte |
| SME streaming | \(80p\) ns |
| 团队唤醒 | 1500 ns / 额外 worker |
| GEMV \(M=1\) 链 | 0.15 ns |
| GEMV \(N=1\) 链 | 4.0 ns |

Python 计划器 `gemm_plan.py` 使用同一候选族和同一价格结构。原生选择器 `folda_choose_schedule_ex` 使用上述 M4 先验，并返回 worker、SME 数、axis、parts 和 `k_block`。能力检查和布局合法性可以排除候选；性能选择由统一价格完成。

## 6. 上层计划

注意力分块、共享 K/V 面板、多消费者分组和区间动态规划继续读取候选合同中的语义映射、资源向量和布局契约。GEMM 候选扩展只增加满足同一合同的物理实现，不缩小语义可行域。流水方式允许上一块 Softmax 与下一块分数 GEMM 重叠时，makespan 仍由资源代数给出。

求解在给定候选和价格下是受限最优。真实缓存行为、未枚举内核和未测量调度不在该最优性声明之内。实际性能由独立计时检验。

## 7. 自有后端约束

- FP32 稠密矩阵使用 FOLDA 自有 NEON、SME、GEMV 和 live 内核。
- 权重打包、A 面板整理、尾块处理和输出恢复由 FOLDA 运行库完成。
- 没有 SME 时退化到自有 NEON、标量和同一布局路径。
- Accelerate 与 OpenBLAS 只出现在显式 `external-reference` 对照构建中。
- 主生成路径默认库选项为 `self`。

当前 Apple M4 体积实验使用上述选择器。测量协议、构建命令和结果见 [GEMM 体积实验](../benchmarks/gemm/README.md) 与 [体积结果](../results/gemm/summary.md)。
