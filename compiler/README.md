# FOLDA 编译器设计

FOLDA 的多消费者研究从冻结的 PyTorch FX 计算图推导共享线性表示。独立的 JSON 入口为矩阵乘法、SwiGLU、RMSNorm 加投影和因果注意力生成 Arm CPU 代码。

## 代码入口

| 输入与问题 | 实现 | 验证 |
|---|---|---|
| 共享表示与 Arm 内核如何联合选择 | [读数求解](folda/readout_joint.py) · [多分支](folda/head_joint.py) | [联合编译](../benchmarks/native/heads.md) |
| 多个 FX 区域如何共用临时存储 | [图求解](folda/graph_plan.py) · [代价](folda/graph_cost.py) · [剪枝](folda/graph_bound.py) · [GEMM 估值](folda/price.py) | [整图实验](../benchmarks/native/graph.md) · [估值测试](tests/test_price.py) |
| 注意力如何自动决定每个切分点 | [逐行求解器](folda/row_range.py) · [穷举核对](tests/test_row_range.py) | [两机实测与模型内选择](../benchmarks/native/range.md) |
| 共享 K/V 面板如何改变最优分块 | [布局定价](folda/row_layout.py) · [穷举核对](tests/test_row_layout.py) | [零试跑与迁移](../benchmarks/native/transfer.md) |
| JSON 描述如何生成原生程序 | [入口](folda/__main__.py) · [Arm 后端](arm_cpu/backend.py) | [示例](../examples/) |
| FX 图如何匹配和替换投影 | [消费者分析](folda/consumer.py) · [图替换](folda/torch_cpu.py) | [KernelBench](../benchmarks/kernelbench/README.md) |
| 怎样改写归一化投影 | [识别](folda/form_graph.py) · [候选](folda/forms.py) | [补充实验](../benchmarks/forms/README.md) |
| 多个读者至少需要几个线性读数 | [逆向传播](folda/demand.py) · [精确消元](folda/demand_space.py) · [分组](folda/demand_groups.py) | [证明](../paper/theory.md) · [测试](tests/test_demand_space.py) |
| 同一图怎样在不同设备选择执行方式 | [按形状和秩缓存的选择器](folda/readout_tuning.py) | [M4 与深超交叉复测](../paper/transfer.md) |
| 怎样联合选择分块、执行重叠和地址 | [区间动态规划](folda/pipeline.py) · [穷举核对](tests/test_pipeline.py) | [Qwen3-4B 实机接入](../benchmarks/pipeline/README.md) |
| 怎样在融合算子中联合选择后端、布局和面板生命周期 | [融合计划](folda/fused_plan.py) | [编译器测试](tests/test_fused_plan.py) |
| 怎样按同一价格选择 SME 面板、GEMV 和行主序 GEMM | [计划器](folda/gemm_plan.py) · [README 中的模型](../README.md) | [计划器测试](tests/test_gemm_plan.py) |
| 图上的投影头怎样按私有 A 打包和块恢复估值，并选出与 arena 相同的执行方案 | [估值](folda/price.py) | [估值测试](tests/test_price.py) |
| 已分块任务何时可执行、何时能复用存储 | [行图](folda/row_graph.py) · [调度](folda/wave.py) · [队列](folda/row_queue.h) | [协作等待](../benchmarks/pipeline/README.md) |

这些研究入口分别由对应驱动调用。JSON 入口不会自动运行所有实验变换。原版 llama.cpp 部署测量保留在[评测目录](../benchmarks/deployment/README.md)。

## 从消费者发现变换

[公共评测 v2](../benchmarks/kernelbench/README.md)新增一个可选的 PyTorch FX 前端。FX 用节点和数据依赖记录模型执行中的操作。原有 JSON 入口继续独立可用。

1. [识别投影](folda/consumer.py)从 Linear 或静态权重转置的 matmul 向后遍历唯一使用者，记录通道向量、标量、激活和归约轴。只接受已知形状和广播方式。可合并的逐元素计算编译为一次 NEON 遍历，矩阵后端使用 FOLDA 自有实现和 [SME](folda/blocked.h)。Accelerate 只作为显式外部基线。
2. 若消费者只需要各行的和或均值，且中间链为仿射运算，直接生成[参数压缩和动态内积](folda/contract.h)。遇到非线性就停止归约改写。其他消费者在原图继续执行。
3. [空间归约](folda/spatial.py)根据转置卷积索引和裁剪条件生成不重叠的输入区间。每区拥有独立的卷积核系数和，代码按实际边界生成。仅在固定推理参数下允许跨越批归一化。
4. 通过 [FX 适配器](folda/torch_cpu.py)替换局部图，[原生构建器](../benchmarks/kernelbench/native.py)保存 C++、汇编和命令。调用前必须 prepare，重用期间不得修改权重。只用于连续 CPU FP32 输入和推理模式。权重、形状或设备变化后重新编译和准备。通过测试的运行环境为 Apple M4。现阶段只处理首个匹配区域，不能自动证明任意图的别名关系或浮点误差上界。

## 编译流程与边界

1. [编译入口](folda/__main__.py)读取 JSON，解析矩阵尺寸、函数名称和统一自有数据流的计划参数。
2. [驱动](arm_cpu/driver.py)调用[后端](arm_cpu/backend.py)，检查输入和策略的合法性。
3. [程序变换](arm_cpu/lowering.py)与[分块计划](arm_cpu/projection.py)决定投影组织、寄存器分配、权重准备和中间结果写回位置。
4. 生成 functions.inc 和 metadata.json，前者给出 C++ 函数与调用表，后者记录各项选择。Clang 将其与[运行时](arm_cpu/runtime.h)及实验程序一起编译。

JSON 入口使用专用算子描述，尚未支持自动搜索任意程序。FOLDA 保留成熟库作为对照与备选路径。[第三方代码归属](NOTICE.md)单独记录。旧实验使用冻结的源码快照。

## SME 代码生成

[后端](arm_cpu/backend.py)生成 FOLDA 自有外积数据流和 [SME 分块计划](arm_cpu/projection.py)。SME 路径使用 graph、tiles、cpp 三个阶段。由于输入明确指定为 SwiGLU，当前直接使用该算子的依赖关系。编译阶段决定每个输出块对应的有效矩形、活动 ZA 拓扑、外积操作数次序和结果地址，生成 C++ 内建函数调用。Clang 在 M4 上生成机器指令。[运行时模板](arm_cpu/sme.h)处理静态权重重排、输入转置和 64 列下投影。Accelerate 和 OpenBLAS 只在显式外部基线构建中出现。

SME 计划的能力记录包含实际 `svl_fp32`、ZA tile 数和 F32F32 外积能力。SME 内核使用连续 streaming region 处理多个 tile，每个 worker 保持独立 ZA 状态。M/N 方向边界按照有效矩形激活 `1×1`、`1×2`、`2×1` 或 `2×2` 个 ZA tile，M4 当前验证的流式 FP32 lane 数为 16。没有满足能力契约的设备保持相同的 tile 和面板顺序，转入 FOLDA 自有 NEON 或标量路径。

| 选项 | 含义 |
|---|---|
| projection | separate、joined、repack 为库路径。sme32 和 sme64 分别生成单分支 32 和 64 列的内核，paired 生成两个分支各 32 列的内核 |
| panel | 按投影输出块预先整理静态权重。调用前运行 Entry.prepare |
| loop | columns 在列块内遍历词元组，rows 顺序相反 |
| pad | 在 Accelerate 的 separate 或 joined 权重行尾增加指定个数的 FP32 位置 |
| handoff | library 使用库下投影。repack 在门控后重排，vertical 按 ZA 列写出，reverse 交换外积操作数后按 ZA 行写出。后三者要求 panel 为真并使用自有下投影 |
| library | 普通计划的矩阵乘法库，或 SME 输入投影计划的下投影库。当 handoff 使用自有下投影时省略此选项 |

**调用条件**　仅在 macOS AArch64 上验证。SME 路径要求 SME2 且流式向量含 16 个 FP32 元素。输入、输出和临时区不能相互覆盖。M 为正数，D、R 为 64 的正整数倍，索引须在有符号 32 位范围内。设 L 为 M 向上取整到 16 的倍数，工作区可统一分配 2LR + 2R + L × Entry.x_stride 个浮点数。额外分配 Entry.weight_floats 个浮点数给 combined。若存在 Entry.prepare_down，再将第三组权重准备至独立的 RD 个浮点数，传给参数 b。静态准备完成后，权重或布局改变都需要重新生成相应缓冲区。

## 单词元和阶段切换

[向量计划](arm_cpu/decode.py)与[内核](arm_cpu/decode.h)处理 M=1。vector 可选 blas、stream、tile。stream 直接读取原始行主序权重，tile 每次累加 64 列，可通过 panel 启用与 SME 相同的权重布局。tasks 设为 1、2、4 或 8，表示独立任务数。fuse_gate 使每个任务负责两路投影的对应列和门控，再等待所有任务完成后计算下投影。向量路径不拆分同一个输出的内积，独立运行时工作区为 4R 个浮点数。

[混合图描述](../examples/mixed.json)用 switches 指定一个单行实现和一个通用实现。[编译器检查](arm_cpu/switch.py)双方的三组权重准备函数及其尺寸是否相同，再发射统一入口。用户只需准备一次权重，工作区按较大路径分配。生成的入口依据实际行数选择内核，选择规则仍由描述文件给定。并行队列使用 macOS 的系统调度接口。矩阵乘法、转置、归一化和 Softmax 已有不依赖 Accelerate 的自有实现，外部向量库只用于显式对照路径。

## 复合算子后端

描述文件可以改用 operators 列表，每项包含算子 op、函数名 name、实现 backend 和可选变换。[计划生成器](folda/operators.py)检查算子与变换的兼容性，生成 C++ 模板实例和入口表。[线性算子](folda/matrix.h)可使用原始权重、调用内重排或静态权重。rms_linear 允许在输入转置时做归一化乘法。[注意力](folda/attention.h)以 block 控制查询行数，以 late 控制输出端归一化，以 partition 选择串行、连续分工或对称分工。产物依赖调用方提供同名的库适配器。

原生调用使用 folda::Args。入口面向实验，调用方须保证以下条件，尺寸和指针不由 JSON 校验。

- 线性算子的 m、k、n 分别为行数、内积长度、列数。k、n 为 64 的正整数倍。x 和 w 是按行存储的输入及权重，extra 是长度为 k 的归一化系数。panel 分配 kn 个浮点数。若选择 packed，先用 panel64 准备。work 分配 (L+m)k+m 个浮点数，其中 L 为 m 向上取整到 16 的倍数。
- 因果注意力要求 m=S、k=n=d，S 和 d 为 64 的正整数倍。x、w、extra 分别为 S×d 的 Q、K、V。panel 预留 2Sd 个浮点数。实验统一分配 2S²+3Sd+S 个浮点数给 work。实际内核仅访问查询分块需要的前缀区域。
- 所有矩阵均连续存储，各缓冲区独立。y 存放 mn 个结果。所有索引和中间地址偏移须在有符号 32 位范围内。SME 代码要求 SME2 且流式向量长度为 512 位。结果只验证了 Apple M4。

```bash
PYTHONPATH=compiler python3 -B -m folda examples/attention.json /tmp/folda-attention
python3 -B -m unittest discover -s compiler -p 'test_operators.py'
```

## 从分块依赖推导顺序和地址

[实验性调度器](folda/wave.py)接受分块任务图，按依赖和消费延迟产生合法顺序，插入异步等待，检查独占更新并生成临时区的字节偏移。按块号、依赖深度和输入次序确定同轮任务的先后。通过现有的[生命周期分析](folda/lifetime.py)计算存活区间，再比较按空隙分配与先分槽后定容量的方案。[图构造](folda/row_graph.py)覆盖 RMSNorm 多路投影和分组查询注意力，实际资源、布局和任务语义仍由各前端声明。该路径与 JSON 和 FX 独立，使用可信静态计划。

可在任意主机运行以下示例。将提前量改成零，可以看到两块归一化结果共用一块地址。

```python
# PYTHONPATH=compiler
from folda.row_graph import projections
plan, steps = projections(128, 4096, 3, 64, vector=True, ahead=1)
print(plan.peak, plan.extent)  # 2097152 2097152
print(steps[:3])              # 两次提交，随后等待第一块
```

## 已实现的投影改写

两个投影使用同一 X，权重分别为 G 和 U。拼接权重矩阵的列得到 $[G\;U]$，有 $X[G\;U]=[XG\;XU]$。前后列区间必须分别对应门控和上投影。原始分支在门控前均已完成内积，因此可以用一次较宽的矩阵乘法生成两块结果。权重已拼接时选择 joined，每次重建时选择 repack，保留两次独立调用 separate 作为对照。

设中间宽度为 R，从 0 开始的第 i 行输入起点为 $2iR$，压紧后写入起点为 $iR$。按行递增处理。第 0 行原地写回，其余行的写入终点 $(i+1)R$ 不超过当前行的输入起点，不会覆盖未来使用的值。此处要求该临时区独占。此变换是否有速度收益由实测决定。

## 编译和复核

在工作区根目录执行。生成器只需 Python 标准库。[图描述](../examples/swiglu.json)包含 FP32 静态尺寸和九个函数选项。输出 functions.inc 和 metadata.json，原生构建见实验脚本。

```bash
python3 -B -m unittest discover -s compiler -p 'test_decode.py'
PYTHONPATH=compiler python3 -B -m folda examples/mixed.json /tmp/folda-mixed
python3 -B -m unittest discover -s compiler -p 'test_arm_cpu.py'
python3 -B -m unittest discover -s compiler -p 'test_projection.py'
PYTHONPATH=compiler python3 -B -m unittest compiler.tests.test_gemm_plan compiler.tests.test_fused_plan
PYTHONPATH=compiler python3 -B -m folda examples/layout.json /tmp/arm-layout
PYTHONPATH=compiler python3 -B -m folda examples/swiglu.json /tmp/arm-projections
```

当前 GEMM 体积实验在 Apple M4 上构建和计时，命令见 [benchmarks/gemm](../benchmarks/gemm/README.md)。

## 实验性多消费者变换

在 `torch.inference_mode()` 下，对普通 CPU 推理模型执行 `gm = torch.fx.symbolic_trace(model.eval())`，再调用 [folda.demand.compile_demands(gm)](folda/demand.py)。若返回 None，保留原图。传入带有原生 dot 函数的已绑定库可使用向量内核。默认使用 PyTorch 双精度点积，便于语义测试。该入口和原有实验独立，权重或静态系数改变时需要重新编译。

对每个特征求和或均值，从一行系数开始反向传播。乘静态向量时系数逐项相乘，加常数时累计偏置，同一值被多次使用时将系数相加。于是 R 个观测量对 N 个输出特征的依赖可表示为矩阵 A 和偏置 c。对于投影权重 W 和偏置 b，离线形成 AW 和 Ab+c。推理保留 R 个输出以及归约之后的原图。若有分支仍需完整输出，或在归约前遇到非线性、动态权重、未知操作，放弃整段变换。实现仅接受首个合格的 nn.Linear 子图。该代数关系在实数上成立，有限精度的误差必须通过工作负载校验。测试需另装 PyTorch。

[实验协议和边界](../paper/README.md) · [共享表示与恢复](../paper/theory.md)
