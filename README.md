# FOLDA

**Fused Operator Lowering and Data Layout Optimization for Arm CPUs**

FOLDA 是面向 Arm CPU 的融合算子研究编译器。它研究的核心问题是**为了算出所有输出，中间张量需要以什么形式存在**。 如果后续计算只读取投影的均值，编译器有机会提前合并权重，省掉整个宽投影。如果另一条分支需要逐元素激活，就必须保留相应信息。

[快速开始](#快速开始) · [算法架构](#算法架构) · [KernelBench](#kernelbench) · [llama.cpp](#llamacpp) · [跨平台对照](#跨平台对照) · [结果与复算](results/README.md)

**论文评测**　[一页两表一图](results/paper/evaluation.pdf) · [实验协议与结果](benchmarks/paper/README.md) · [跨设备自动选择](benchmarks/paper/transfer.md)

| 评测 | 目前可以确认的结果 |
|---|---|
| 七个多消费者合成图，Apple M4 | 相对 PyTorch、TorchInductor 和同后端 Independent 的几何平均加速为 **1.78×、1.60×、1.21×**。五个案例的五个种子均快于 Independent。 |
| 设备选择，M4 与深超鲲鹏 920（OpenBLAS 0.3.34） | 同一选择器在 8 组新图中有 6 组选择不同。相对两台机器共用的逐图最佳固定方案，几何平均加速为 **1.027×**。 |
| KernelBench Level 2，Apple M4 | 全部 100 题完成 CPU 前向。37 题部分生成，33 题通过双参考校验，31 题的耗时中位数低于 PyTorch。 |
| llama.cpp，Qwen3-4B，Apple M4 | 实验路径已接入全部 36 层的输入处理。512 词元输入、生成 16 词元时，上游完整请求为 **7.031 s**，联合调度为 **5.959 s**，同后端固定同步分块为 **5.896 s**。 |
| 合成融合图，Apple M4 与 Linux Arm | 归一化投影的自动方案相对同一矩阵库执行的原图分别加速 **5.12×** 和 **6.40×**。窄投影在两机上都略慢。两平台使用不同形状。 |

**多消费者需求分析。** 当四个读出只依赖两个独立方向时，先读两个方向再恢复四路输出，在两个较大合成图上相对最佳未压缩候选的加速比分别为 [M4 的 1.25×、1.23×](benchmarks/demand_space/README.md) 和[深超采用 OpenBLAS 0.3.34 时的 1.13×、1.12×](benchmarks/demand_space/shenchao.md)。结果依赖数学库和执行方式，分阶段选择也达到相同结果。Qwen3-4B 首层实测的一组固定键值中，对任意查询恢复单头注意力输出，从第 129 个词元起需要全部 128 个线性方向。[数学证明](benchmarks/demand_space/theory.md) · [与 TASO、Mirage、Prism 的对照](benchmarks/demand_space/related.md)

## 快速开始

在仓库根目录运行以下命令。Python 3.10 及以上版本可在 x86 或 Arm 上生成代码和复算公开数据。完整图测试还需要 PyTorch，未安装时相关用例会跳过。

```bash
python3 -B results/verify.py
python3 -B benchmarks/pipeline/report.py results/pipeline
python3 -B -m unittest discover -s compiler -p 'test_*.py'
python3 -B -m unittest discover -s benchmarks/deployment -p 'test_*.py'
PYTHONPATH=compiler python3 -B -m folda examples/attention.json output/attention
PYTHONPATH=compiler python3 -B -m folda examples/mixed.json output/mixed
```

`functions.inc` 包含生成的 C++ 函数与入口表，`metadata.json` 记录执行计划。实际运行原生代码需要目标机器的编译器、指令集和数学库。复算公开表格无需模型权重或 Arm 设备。

## 算法架构

设 $h$ 是计算图某处分界上的中间值，$s$ 是后续仍可用的其他输入，$F(h,s)$ 包含全部要求的输出。若对所有合法的 $s$ 都有 $F(h,s)=F(h',s)$，后续计算就无需区分 $h$ 和 $h'$。编译器尝试寻找表示 $R$ 和读出函数 $G$，使 $G(R(h),s)=F(h,s)$，再比较准备成本、实际计算量和临时存储。实数等式只给出候选，浮点实现仍要独立验证。

```text
数学语义             编译器中的程序表示                        硬件执行
────────             ───────────────────                      ────────
PyTorch FX 计算图 ─┬─► 投影、逐元素链和归约 ─► 局部替换 ──────► 矩阵库 + 原生后处理
                  │    consumer / torch_cpu                    未匹配区保留 PyTorch
                  ├─► 仿射读者的联合行空间 ──► 分组与读数恢复 ─► PyTorch CPU 推理
                  │    demand / demand_space / demand_groups    研究原型，显式调用
                  └─► 多个输出对中间值的需求 ─► 枚举等价表示 ──► 静态准备 + 在线计算
                       form_graph / forms                       研究原型，显式调用

JSON 算子描述 ───────► 分块、布局、矩阵寄存器与写回计划 ───────► C++ / Arm 指令
                       arm_cpu/driver → lowering → projection

有序行区间 ─────────► 联合选择分块、重叠边界和临时地址 ──────► Qwen3-4B 预填充实验
                       pipeline / ggml                          单序列、固定形状

分块任务图 ─────────► 读写依赖、等待、临时区生命周期与地址 ──► 矩阵与向量任务协作
                       row_graph / wave                         独立调度实验

验证与计时           完整前向 → 双精度与单精度参考 → 只统计合格候选的加速比
```

FX 是 PyTorch 记录操作及其依赖关系的图表示。上图列出已有入口和实验路径。命令行使用 JSON 入口，KernelBench 的矩阵题使用 FX 路径。表示搜索和分块调度目前分别验证，尚未合并为一个自动求解器。

以 $H=XB$、$Y=HC$ 为例，$X$、$B$、$C$ 的形状依次为 $256\times1024$、$1024\times4096$、$4096\times64$。当 $B,C$ 固定、只需 $Y$ 且允许改变浮点运算顺序时，可预先生成 $BC$，在线计算 $X(BC)$，省去 $256\times4096$ 的 $H$。如果还需要每行的平方和，第 $i$ 行可由 $x_i(BB^\mathsf{T})x_i^\mathsf{T}$ 求出。若需要 $\mathrm{ReLU}(H)C$，这个替换一般不成立。权重变化须重新准备，数值抵消也可能使候选失效。

[编译流程](compiler/README.md) · [表示推导与求解](benchmarks/forms/README.md) · [浮点误差反例](benchmarks/conditioning/README.md) · [索引输入与预计算](benchmarks/indexed/README.md) · [分块调度](benchmarks/wave/README.md)

## KernelBench

[固定版本](https://github.com/ScalingIntelligence/KernelBench/tree/423217d9fda91e0c2d67e4a43bf62f96f6d104f1) 的 270 份任务文件已核对哈希。本次执行 **Level 2 全部 100 题**，使用 Apple M4、原题尺寸和 CPU 推理模式。结果不参与官方 GPU 排名。

| 主评测路径 | 题数 | 统计方法 |
|---|---:|---|
| 全部由 FOLDA 生成 | 0 | 独立原生对照另列 |
| 部分生成，合格且更快 | 31 | 其中 30 题在全部三个种子上更快 |
| 部分生成，合格但未加速 | 2 | 第 59、68 题为 0.9925×、0.9999× |
| 部分生成，数值失败 | 4 | 第 14、18、55、56 题，排除出合格速度统计 |
| 框架回退 | 63 | 卷积类只运行 PyTorch 原图，未计为生成或加速 |

矩阵题测量整个前向，逐进程预热 3 轮、计时 5 轮，先取进程内中位数再跨三个种子取中位数。相对 PyTorch 单精度和双精度参考的最大绝对误差都必须 **严格小于 $10^{-4}$**。速度比为原图耗时除以候选耗时。算子复测时后台有模型下载，接近 1 的差异需谨慎解释。

- 33 题合格部分生成的速度比中位数为 **1.021×**，几何平均为 **1.150×**。只看使用 Accelerate、没有归约改写的 32 题，几何平均为 **1.026×**。
- 第 51 题把均值移过线性投影，完整前向由 **160.54 ms 降至 3.62 ms**，加速 44.39×。第 18 题相对双精度误差仅 $1.88\times10^{-6}$，相对单精度误差达 $1.70\times10^{-4}$，仍判失败。
- 第 9、12、63、76 题另测了全原生 Arm 可伸缩矩阵扩展（SME）实现。四题均通过，但相对相同后处理的 Accelerate 只有 **0.887–0.935×**。这四题与主表重合。

另有一批[与 TorchInductor 的九题配对实验](results/peers/inductor.csv)。双方均通过 7 题，FOLDA 在这 7 题的三个进程中均更快，速度比中位数 **1.028×**。第 14、18 题双方均超差。该子集包含开发时已知的案例，不能代表全套 100 题。

[逐题耗时与误差](results/deployment/level2.csv) · [分组统计](results/deployment/level2-groups.csv) · [失败明细](results/deployment/level2-failures.csv) · [原生对照](results/deployment/native-controls.csv) · [运行协议](benchmarks/kernelbench/README.md)

## llama.cpp

### 接入 FOLDA 的真实请求

在 Apple M4 上对 Qwen3-4B 的分组查询注意力按键值组分块。输入处理的 36 层均执行 FOLDA 自定义节点，逐词解码沿用上游。四种服务配置按正反顺序各运行一次。每种输入长度使用四个配对请求，生成 16 个词元，不复用提示缓存。下表为客户端中位数，单位为秒。

| 输入长度 | 指标 | 原版 | 联合调度 | 旧协作流水 | 固定同步分块 |
|---:|---|---:|---:|---:|---:|
| 128 | 首词 | 0.967 | 0.835 | 0.836 | **0.823** |
| 128 | 完整请求 | 4.333 | 4.192 | 4.203 | **4.188** |
| 512 | 首词 | 3.626 | 2.553 | 2.558 | **2.490** |
| 512 | 完整请求 | 7.031 | 5.959 | 5.963 | **5.896** |

512 词元时联合方案相对上游的首词延迟降低 **29.59%**，完整请求降低 **15.25%**。服务端输入吞吐从 141.21 提高到 200.57 词元/秒，首词之后仍约 4.4 词元/秒。峰值常驻内存从 16.563 增至 16.573 GB。三种接入方案在四个检查点均通过双参考和上游分数核验。固定同步分块最快，说明当前结果支持改变注意力执行形式，尚不能把收益归因于联合调度。

深超 Linux Arm 与 M4 也重放了相同的真实首层注意力输入，比较同一工作区预算内的候选。长度 512 的单组注意力上，两档预算、两台机器共 20 次进程内比较，旧协作流水都快于联合方案。深超尚未运行 Qwen3-4B 整模型。

[联合调度推导与反例](benchmarks/pipeline/README.md) · [完整请求与吞吐](results/pipeline/model.csv) · [逐进程算子对照](results/pipeline/operators.csv) · [深超硬件计数器](results/pipeline/counters.csv) · [数值校验](results/pipeline/checks.csv)

### 早期独立上游基线

以下数据来自另一批次，仅作基线和分段分析。新实验的配对加速比以上表同批次原版服务为准。

**测量原版 [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/0da2b846c5ab3a009f8ee022e065c95a3c4f4ac4) 上的 [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c)**，用于确定模型优化应优先关注的阶段。设备为 Apple M4 Mac mini，24 GiB 统一内存，macOS 26.4。仅用 CPU 和 Accelerate，关闭 Metal、GPU 卸载及 Flash Attention。将全部 398 个 BF16 权重张量精确展开为 FP32，逐元素核验。键值缓存也使用 FP32。参数约 16.09 GB，基准进程峰值常驻内存为 16.41–16.68 GB。

| llama-bench 阶段 | 输入或已有缓存长度 | 1 线程，词元/秒 | 4 线程，词元/秒 |
|---|---:|---:|---:|
| 输入处理 | 128 | 101.47 | 143.13 |
| 输入处理 | 512 | 96.25 | 162.01 |
| 逐词生成 | 128 | 4.03 | 4.49 |
| 逐词生成 | 512 | 3.77 | 4.42 |

上表使用合成词元。生成只计缓存准备完成后的 16 步。下表用 `llama-server` 测量四线程单槽串行请求，输入为 WikiText-2 的不重叠片段，关闭提示缓存。每个长度预热一次，报告 8 次请求的中位数。计时含本机 HTTP 通信，不含分词与服务启动。

| 输入长度 | 首词延迟 | 后续每词耗时 | 完整 16 词元请求 |
|---:|---:|---:|---:|
| 128 | 0.968 s | 224.42 ms | 4.334 s |
| 512 | 3.702 s | 226.99 ms | 7.107 s |

512 词元输入时，含投影、归一化和缓存操作的注意力段占 **53.21%**。逐词生成时，前馈网络段占 **64.94%**。分段计时单独运行，未用于上表。两种输入长度各在输入结束和后续第 8 步检查全词表分数，四处均通过官方单精度与独立双精度参考。另一份单精度整段重算在一处超差。四个检查点不能代表所有请求。

[吞吐](results/deployment/formal/benchmark.csv) · [请求延迟](results/deployment/formal/latency.csv) · [分段](results/deployment/formal/profile.csv) · [数值核验](results/deployment/formal/validation.csv) · [矢量图](results/deployment/platforms.pdf) · [构建与复现](benchmarks/deployment/README.md)

## 跨平台对照

### 改变中间表示能省多少计算

以下为单线程合成图的完整前向耗时中位数，单位为微秒。各行在**同一台机器、相同形状、相同数学库**内比较。原图取不预合并静态权重时最快的可用分块或缩放方案，最佳取枚举中合格的最快候选，自动方案按预计复用 1,024 次选择。时间不含搜索、绑定和静态准备。

| 设备与矩阵库 | 计算图 | 候选数 | 原图 | 最佳 | 自动 | 原图 / 自动 |
|---|---|---:|---:|---:|---:|---:|
| M4 · Accelerate | 连续矩阵乘法 | 4 | 2033.08 | 50.25 | 53.71 | 37.85× |
| M4 · Accelerate | 均方根归一化后投影 | 12 | 2020.42 | 394.75 | 394.75 | 5.12× |
| M4 · Accelerate | 双投影与行内积 | 14 | 179.67 | 9.63 | 9.63 | 18.67× |
| M4 · Accelerate | 含 ReLU 分支 | 6 | 196.21 | 152.17 | 152.17 | 1.29× |
| M4 · Accelerate | 窄投影 | 12 | 15.58 | 15.58 | 15.96 | 0.977× |
| Linux Arm · OpenBLAS | 连续矩阵乘法 | 4 | 620.15 | 45.69 | 45.69 | 13.57× |
| Linux Arm · OpenBLAS | 均方根归一化后投影 | 12 | 626.08 | 97.79 | 97.79 | 6.40× |
| Linux Arm · OpenBLAS | 双投影与行内积 | 14 | 819.65 | 89.63 | 98.36 | 8.33× |
| Linux Arm · OpenBLAS | 含 ReLU 分支 | 6 | 860.46 | 728.37 | 728.37 | 1.18× |
| Linux Arm · OpenBLAS | 窄投影 | 12 | 67.73 | 67.73 | 68.35 | 0.991× |

Linux Arm 数据来自深超实机，OpenBLAS 0.3.34 报告 `ARMV9SME`。两平台各测五个种子，形状见[数据说明](results/README.md)。连续矩阵乘法用于检验已知结合律。归一化投影在 M4 的自动搜索、绑定、准备分别约 159、579、5,149 微秒，估计需复用 4 次才能摊销。深超双投影自动方案比最佳慢 9.74%。在刻意构造的抵消输入上，合并计算范数的方案可能超差，当前需显式启用。

[Apple M4 全表](results/forms/M4-summary.csv) · [Linux Arm 全表](results/forms/Linux-summary.csv) · [抵消反例](results/forms/M4-cancellation.csv) · [矢量图](results/forms/forms.pdf)

### 矩阵库、图编译器与同公式实现

下表按任务和设备分组，只在同一行内比较耗时。不同批次的第 51 题有不同的图改写路径和计时结果。

| 任务 | 平台 | 对照耗时 | FOLDA 耗时 |
|---|---|---:|---:|
| 矩阵乘法，$M=1024,K=N=8192$ | M4 | Accelerate 79.57 ms | 分块 SME 82.26 ms |
| 归一化投影，交错复测 | M4 | TorchInductor 2347.06 μs | 自动 394.29 μs |
| 归一化投影，交错复测 | Linux Arm | TorchInductor 3503.30 μs | 自动 135.25 μs |
| 第 51 题，多消费者分析 | M4 | TVM Relax 原投影 162.49 ms，同公式 2.43 ms | 3.58 ms |
| 第 51 题，多消费者分析 | Xeon Gold 6348 | TVM Relax 原投影 442.80 ms，同公式 10.86 ms | 19.14 ms |
| 稀疏投影双消费者 | M4 | Scorch 矩阵乘法路径 559.67 μs | 85.67 μs |
| 稀疏投影双消费者 | Xeon Gold 6348 | Scorch 矩阵乘法路径 1367.68 μs | 115.95 μs |

TorchInductor 编译原公式，库和运行时也会影响差距。TVM Relax 的同公式版本手工提供了压缩权重和相同点积，快于 FOLDA。Scorch 对照只涵盖专用稀疏乘法及相同后处理。独立的同公式手写复验中，手写耗时除以自动耗时在 M4 为 0.993–1.005，在深超为 0.965–0.999。**现有证据支持通过改变计算形式减少工作量，尚未显示自动代码优于同公式手写。**

[矩阵乘法](results/peers/gemm.csv) · [M4 图对照](results/peers/m4.csv) · [Xeon 图对照](results/peers/xeon.csv) · [同公式 M4](results/forms/M4-batch.csv) · [同公式 Linux Arm](results/forms/Linux-batch.csv)

完整模型还会限制局部收益。例如在 M4 上，MiniLM 长度 128 的首层前缀从 95.18 μs 降至 36.72 μs，共用输出地址复测时完整编码器仅减少约 0.90%，额外表占 143.13 MB。ALBERT 有 65/216 个完整编码器请求超差。[编码器数据与限制](results/README.md#编码器与数值压力测试)

## 仓库导航

| 目录 | 内容 |
|---|---|
| [compiler/](compiler/README.md) | `folda/` 保存图分析和变换，`arm_cpu/` 保存原生代码生成与运行时，`test_*.py` 为编译器测试 |
| [examples/](examples/) | JSON 输入示例，包括注意力、SwiGLU 和混合计算阶段 |
| [benchmarks/](benchmarks/README.md) | 按研究问题组织的构建、验证、计时和汇总程序 |
| [results/](results/README.md) | 可公开复算的计时样本、逐项对照、失败案例和英文矢量图 |
| `output/`、`experiments/` | 本地生成物与历史实验快照，由 Git 忽略。原始权重、语料、远端配置和构建目录不随仓库发布 |

[MIT 许可证](LICENSE) · [第三方代码归属](compiler/NOTICE.md) · [KernelBench 许可证](benchmarks/kernelbench/LICENSE.KernelBench)
