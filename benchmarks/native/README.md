# Arm 原生算子与 CPU、SME 协同执行

在相同的原生内核集合中，联合读数对独立读数的收益可以直接测量。大矩阵也能独立执行。两台机器上更有效的协同方式是各线程就地整理自己的输入行块，再交给 SME 计算。把乘加任务分给 NEON 和 SME 两组线程，在本批形状中均落后。

[多分支联合编译实验](heads.md)把分支宽度、权重布局、恢复位置与执行方式放在同一搜索空间中，并验证跨权重计划复用。

[多区域计算图](graph.md)把分支宽度、分组、原生执行、预计调用次数和共享工作区预算纳入同一求解器，附两机留出测试、配对复测与剪枝证明。

[历史注意力流水对照](phases.md)在同一 llama.cpp 构建中隔离矩阵后端、Softmax 和流水重叠，并保留旧三方案选择的复算方法。

[逐行自动分块](range.md)在所有合法行边界上求解。两台机器采用同一算法，按自动方案比实测最快方案慢多少进行评价，并在 llama.cpp 中复核实际选择。

[布局与迁移](transfer.md)在同一次搜索中决定是否跨块复用 K/V 面板，测量不依赖目标提示试跑的选择、完整预填充和生成。

## 执行边界

- [联合读数](../../compiler/folda/readout_joint.py) 的 `native_only=True` 把库模式从定价、分组下界和代码生成中同时排除。冻结权重用 FP64 逐元素乘、归约，推理用 NEON、SVE 或满足条件的 SME2 读数。检查返回的 status。签名不匹配、图不合格或验证失败时仍明确返回原图和拒绝原因。独立读数的组内宽度恒为消费者数。联合读数可以选择精确行基。两者使用同一组原生内核。
- [SGEMM](../../compiler/folda/gemm.h) 实现正维度、行主序 FP32 矩阵乘加，支持 NN、NT、TN、TT、行间距、尾块以及有限的 alpha、beta。输入输出互不重叠。B 可以每次动态整理，也可以在权重冻结后保存一次。A 和 B 按 K 连续组织为面板。每个工作线程独占输出块，按原 K 顺序做 FP32 融合乘加，不跨线程拆分 K。该接口未实现 BLAS 各种零尺寸及特殊浮点值的完整语义。
- [NEON](../../compiler/folda/gemm.cpp) 微块为 8×8。[SME](../../compiler/folda/gemm_sme.cpp) 在流式状态读取 FP32 向量长度 L，使用四个 ZA 子块形成 2L×2L 的输出块。SME 与基线分开编译，执行前探测能力。两台机器实测 L 均为 16，尚未在第三种流式向量长度上做实机验证。大矩阵只要求 SME 的 FP32 外积能力，不要求 SME2。NEON 是指令集。Accelerate 和 OpenBLAS 是独立对照。
- [固定形状 Linear](../../compiler/folda/native_linear.py) 接受推理态 torch.nn.Linear、两个独立的二维 CPU FP32 张量和动态库路径。编译时复制冻结参数、校准和对照验证，只在推理时复用所选原生计划。形状变化或验证失败时报错。底层计划独占临时存储，Python 接口串行化同一实例的调用。
- [流水算子](../pipeline/portable.cpp) 在 FOLDA_NATIVE 下使用标准数学函数、原生矩阵乘法和原有行队列。三分支投影允许把相邻列合并并保存权重布局。注意力的 QK 转置乘法和概率乘 V 都包含动态整理开销。旧库路径保留作对照。原生动态库检查依赖和未定义符号。Python 校准与参考计算仍可加载库。
- [llama.cpp](../pipeline/inject.py) 增加 CMake 选项 FOLDA_NATIVE。关闭 GGML_BLAS、GGML_ACCELERATE 和 GGML_METAL，使用同一二进制，环境变量选择上游注意力或 FOLDA。其余层由 ggml 执行。没有用原生读数代替模型的所有线性层。

## 选择与归因

[联合求解](../demand_space/joint.md) 的代价表保留高层宽度和实现方式之间的交互。对于普通稠密乘法，[调度器](../../compiler/folda/dense.py) 给出相应的物理选择。两类计划采用相同的设备能力与实测定价原则。当前各自求解，尚未形成覆盖整张图和所有大矩阵的全局最优性证明。

设共有 U 个输出块，分别用 s 个 SME 线程和 p−s 个向量线程处理全部任务时，测得时间为 S 和 V。两组独立时，分给前者 u 块的预计完工时间为

$$
T(u) \approx P_A+\max\{uS/U,(U-u)V/U\}+\epsilon(u).
$$

S、V 包含启动及整理成本，因此只用均衡点 $u\approx UV/(S+V)$ 生成候选，不把该式当作无偏的总时间预测。余项包括共享带宽、启动、缓存与不均衡的影响。每组至少给每个线程一个块。再实测按行和列展开的静态切分、共享队列动态领块、纯向量、纯 SME 和线程自行整理 A 面板的方案。每个候选四次，首轮预热，按后三次中位数选取，随后重新计时。混合方案不预设两种执行资源可以线性叠加。

### 联合读数

[逐图表](../../results/native/readouts.csv) 的前七种是既有合成结构。额外十二种改变 K 与秩，另有两个八消费者图。五种子、五轮预热、25 轮乱序完整前向。每种子先取中位数，再按图取五种子中位数。校准是独立的 168 个点，M4 用时 8.10 秒，Linux 67.70 秒。原生与库对照复用同一张校准表，重定价原生候选时过滤库项。

| 平台 | 七图对原生独立 | 21 图对原生独立 | 21 图快 / 同计划 / 慢 | 21 图对分阶段 |
|---|---:|---:|---:|---:|
| M4 | 1.230× | 1.094× | 9 / 10 / 2 | 1.002× |
| 鲲鹏 | 1.144× | 1.078× | 13 / 4 / 4 | 1.042× |

分阶段先按库成本选宽度再重选执行方式。本轮原生限制和不受限的联合计划完全相同。两台机器 210 次联合选择均保留整体分组，满秩图与独立计划相同。没有证据表明拆组本身加速。M4 的 pack2 指每次处理两行的 SME2 内核，Linux 的 sve2 在本表是两行 SVE 实现的模式名。表中倍率相对各自设备的对照。

直接使用相同 Torch 种子时 105 对摘要均不同。改用不同平台的正态采样后仍有 52 对不同。因此本批正式记录使用 NumPy PCG64 整数采样和二的幂次缩放。核对预留样本、前向输入、权重、偏置与各消费者掩码，105 对完全相同。新输入与历史论文输入分开统计。这些图均非 KernelBench 原题。

### 通用矩阵乘法

[计划及准备时间](../../results/native/plans.csv) · [所有候选](../../results/native/gemm.csv) · [较早一轮](../../results/native/earlier-plans.csv)

四线程预算，形状采用 M×N×K。各实现的前向调用含 A 整理、启动与汇合。原生稳态允许 B 预排布。库组取四线程设置的单次调用、四路单线程按行或列切分中实测最快者。测试集事后最优对照偏向库。另列动态 B 与单线程库，便于判断一次性调用的代价。每个输入使用种子 17629，候选计时 3 轮预热和 9 轮测量。主组与显式库切分组分别乱序，未跨组随机化。两台机器输入按字节核对。

| M×N×K | M4 对最快库 | 鲲鹏对最快库 | M4 / 鲲鹏收支平衡次数 |
|---|---:|---:|---:|
| 1024×1024×1024 | 1.014× | 2.026× | 15919 / 280 |
| 128×4096×2560 | 1.803× | 2.880× | 326 / 196 |
| 512×4096×2560 | 1.195× | 2.477× | 1340 / 204 |
| 2048×2048×2048 | 0.909× | 1.422× | 无 / 647 |

本轮四形状几何平均为 1.187× 和 2.129×，较早一轮为 1.213× 和 2.013×。两轮间加入了投影权重复用接口，保留两套原始样本和源文件摘要。库的自动并行度随机器和形状变化，Linux 单次库调用的进程 CPU 时间接近墙钟时间。显式分块库对照在该机四个形状上均更快。最初只设置进程允许的 CPU 集合时，四线程都跑在同一个核。正式实验逐线程绑定并保留 CPU 时间比。M4 没有强制固定性能核。

本轮全部选中 panel。它将 A 的整理分到各工作线程，相对同内核、串行整理 A 的四线程实现加速 1.035–1.156×。每个形状实测最快的 NEON 和 SME 混合分工均慢于最快纯 SME 乘加方案。动态 B 的单线程 M4 在四种形状上也都慢于单线程库。当前结果支持固定权重复用。校准耗时较高，部分调用很难收回准备开销。

表中一次性成本为 B 整理和分配加上整个搜索的墙钟时间，试跑包含在搜索内，不重复累计。为保守起见，库的一次性成本按零计。若库稳态更快或持平，正准备成本无法收回。否则按准备成本除以每次节省时间向上取整。packed_bytes 为 A、B 面板空间，不含输出、线程栈及运行库。每工作线程另有最多 64 KiB 的尾块暂存。

### 算子与模型

[算子明细](../../results/native/operators.csv) · [三分支对照](../../results/native/projection.csv) · [模型检查](../../results/native/model.csv)

冻结原 M4 16001 号记录中的调度，跨机一致使用。算子预热 3 次再交错计时 25 次。352×1024 的归一化输入送至三个各 64 列的读者。采用原异步调度，单位为微秒。

| 平台 | 原生三分支 | 合并列 | 合并并复用权重 | 同调度最快库 |
|---|---:|---:|---:|---:|
| M4 | 465.79 | 320.54 | 257.63 | 222.00 |
| 鲲鹏 | 3325.21 | 3593.94 | 1678.51 | 1822.84 |

鲲鹏仅合并时更慢，结合权重复用才获得收益。完整投影相对自身三分支加速 1.81× / 1.98×，相对库为 0.862× / 1.086×。这里的收益来自共享布局和输入整理，没有压缩数学秩。Qwen3-4B 第 0 层真实单键值组注意力 128 / 512 词元下，异步原生路径相对库分别为 M4 0.803× / 0.838×，鲲鹏 0.938× / 1.105×。对照只替换矩阵乘法，softmax 同为标准库标量指数。未对照 Apple vDSP 的优化版。

M4 上 Qwen3-4B FP32、四线程、批大小与微批 512、FP32 KV，使用原固定输入与 8 步强制续写。图跟踪显示每次预填充 36 个 kqv 自定义节点，解码仍走 ggml。每个长度和路径各运行两次普通前向及两次带跟踪前向。与同二进制的上游路径比较预填充末尾和第八步全部 151936 个词表分数，最大绝对误差 3.148×10⁻⁵ 以内。每条路径仅有一次无探针的预热后计时，保留作诊断，无法据此宣称请求级加速。没有在这里测首词延迟、吞吐或服务内存。旧的服务结果使用不同后端，不能移用。此处验证注意力接入，不把收益归给联合读数。

## 复现入口

主机为 Apple M4，24 GiB、macOS 26.4、Apple Clang 21、PyTorch 2.8.0、系统 Accelerate。系统负责调频。深超为鲲鹏 920 系列，CPU part 0xd22，608 个逻辑核，userspace 调频策略，Clang 23 开发版、PyTorch 2.7.1+cpu、OpenBLAS 0.3.34 ARMV9SME。Linux 没有报告 SME2。正式矩阵作业使用同一 NUMA 节点的 47–50 核，读数仅用一个核。Apple 的多线程模式设置为最多四线程，实际并行度由系统选择。所有运行使用 FP32 输入、不启用 fast-math，门限为最大绝对误差严格小于 1e-4。大矩阵对 FP32 与 FP64 参考均检查，注意力另对原始捕获值检查。模型只对照上游 FP32 分数。

仅复算需要 Python 标准库。从 Git 仓库根目录执行 `python -B results/verify.py`，或 `python -B benchmarks/native/verify.py` 单独检查。公开的 gzip 文件含每轮原始耗时、误差、决定与校准记录。`earlier-` 保留增加权重复用接口前的一轮，便于检查波动。模型归档只保留输入哈希、跟踪摘要和误差上界。无模型、原始 logits 和服务器日志。

重测使用独立工作树。先按 [流水复现](../pipeline/README.md) 生成真实输入，将 128 和 512 词元的第 0 层 q、k、v、y 文件放在 `experiments/pipeline/inputs/`。调度取原 M4 记录 `16001.json` 的 joint、wave 和 sync128，已存为 [schedules.json](schedules.json)。M4 设置 PYTHON 为含 PyTorch、NumPy 的环境。每个脚本要求相应的输出目录尚不存在。

```bash
FOLDA_PAIRED=1 bash benchmarks/demand_space/joint.sh
bash benchmarks/native/run.sh
"$PYTHON" -B benchmarks/native/linear.py
# 在单独的空目录运行，BASE 指向已核验的 llama.cpp 0da2b84 和 GGUF 文件所在目录
bash "$REPO/benchmarks/native/model.sh" "$BASE"
```

Linux 工具链与 BLAS 的相对目录沿用 [深超运行说明](../README.md)。本机旧 libgcc 缺少 SME ABI 状态管理函数。用 Debian 的 [compiler-rt 19.1.7](https://deb.debian.org/debian/pool/main/l/llvm-toolchain-19/libclang-rt-19-dev_19.1.7-3+b1_arm64.deb) 中的静态 builtins，放在 `experiments/native/rt/builtins.a`。不需要安装系统包。解包可在准备机器上执行，脚本再次检查归档内的静态库哈希。此依赖处理 SME 调用约定，不提供矩阵乘法。

```bash
mkdir -p experiments/native/rt
echo 'fbf03af1959c43c92d990fe48a6bee9ac9f946b96641e84e693ede5ef9698f77  rt.deb' | sha256sum -c -
dpkg-deb --fsys-tarfile rt.deb | tar -xO ./usr/lib/llvm-19/lib/clang/19/lib/linux/libclang_rt.builtins-aarch64.a > experiments/native/rt/builtins.a
```

Linux 只提交 Donau 作业。为两种测量各建独立目录，内含 toolchain.sh、compiler 和 benchmarks。四路矩阵作业另备上面的运行库和真实输入。若要运行 Linear 冒烟检查，在矩阵作业脚本末尾加上 `"$py" -B benchmarks/native/linear.py`。

```bash
# 单线程读数作业
sed '2i export FOLDA_PAIRED=1' benchmarks/demand_space/joint.sh > donau.sh
DONAU_QUEUE=q_hpcapp bash benchmarks/submit.sh
# 四核矩阵作业，另一个新目录
cp benchmarks/native/run.sh donau.sh
FOLDA_TEAM=4 DONAU_QUEUE=q_hpcapp bash benchmarks/submit.sh
```

导出时把两机 joint-run 和 dense 目录分别放在 `RAW/m4/` 与 `RAW/linux/`，将模型运行目录放在 `RAW/model/eval/`。在独立工作树运行 `python -B benchmarks/native/verify.py RAW`。脚本对比跨设备摘要，复算选择器和延迟，并写入 results/native。不要用尚未配对的测量覆盖归档。

### 编译器接口

```python
from folda.native_linear import NativeLinear

# fc 是 eval 状态的 torch.nn.Linear，三个张量均为同形状的连续 CPU FP32 输入
op = NativeLinear(fc, pilot, validation, "dense/native.so", workers=4)
y = op(x)
print(op.stats["selected"], op.stats["pack_ns"], op.stats["search_ns"])
```

测试脚本用留出的第三个输入检查冻结快照，并确认更改形状被拒绝。两机都通过 33×117 到 89 列的带偏置尾块和 256×1024 到 768 列的无偏置投影，双精度参考最大误差小于 4×10⁻⁶。该接口供显式编译使用，不会自动替换未分析的任意 PyTorch 图。
