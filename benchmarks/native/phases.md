# 为什么最快的单组流水在整层可能落后

[SMEPilot §4.2、图 6 和图 12(b)](https://arxiv.org/pdf/2606.16332) 将注意力分为两个矩阵阶段和中间的 Softmax。每块按 $QK^\top\to\mathrm{Softmax}\to PV$ 的依赖执行。独立块能让 SME 的矩阵工作与 CPU 的向量工作重叠。论文在 M4 Pro、长度 4096 的注意力消融中给出 98.1 ms 与取消流水的 202.7 ms。这个比值只衡量该配置下的注意力。它没有测量我们的 M4、序列长度、线程预算或整模型。

## 以前的结果是否退化

- [早期七个合成读数图](../../paper/data/performance.csv)在 M4 相对 PyTorch、TorchInductor、Independent 分别为 1.7785×、1.5966×、1.2119×。[固定数学表示后改实现](../../results/demand_space/fixed.csv)相对原版 FOLDA 为 1.9184×。[原生读数复测](../../results/native/readouts.csv)前七个对应图相对同后端 Independent 为 1.2297×，相对同轮库方案为 2.0161×。不同轮输入有变化，不把这些数字连乘或当作同一二进制回归。新五个残差图的 1.074× 计量的是另一批完整前向，分母也不同。
- 早期 [Qwen3-4B 服务](../../results/pipeline/stages.csv) 开启上游 GGML_BLAS 和 GGML_ACCELERATE，512 输入加 16 输出的整请求从 7.027 降至 5.962 秒。后来的[无 BLAS 诊断](../../results/native/model.csv)关闭了整个 ggml 的两项配置，上游本身一次预热后预填充就达到 31.488 秒。不能将它与最初的服务数据直接相除。该次带探针的上游 512 预填充中，36 层 FFN 区间相加约 22.0 秒，早期[分阶段记录](../../results/pipeline/stage-profile.csv)约 1.66 秒。两个配置同时改变，这个比较只定位受影响的范围。
- 旧的 [joint](../../compiler/folda/pipeline.py) 在一对前后台线程内决定区间、相邻重叠与地址。它能选择串行边界。然而 [ggml 封装](../pipeline/ggml.cpp) 为该方案预留两条前台通道各带一个后台线程，sync128 直接使用四个前台通道。旧求解器缺少把两类线程配置放在一起定价的步骤。多分支 FX 投影求解器属于另一条执行路径。

## 同二进制归因

M4 24 GiB，macOS 26.4，Apple Clang 21。固定 llama.cpp 0da2b84、CPU 四线程、FP32 Qwen3-4B 和 KV 缓存、batch 与 microbatch 512、上下文 $n+256$、关闭 Metal、OpenMP 和 Flash Attention。上游 ggml 始终保留 BLAS 和 Accelerate。一个二进制内独立编译三种注意力实现，按目标文件核实未定义符号。library 使用 Accelerate 矩阵乘与 vDSP/vForce，scalar 保留矩阵库并改用标量指数，native 使用 FOLDA 原生矩阵乘和标量指数。后两种都使用标准库 expf。原生注意力不回退矩阵库，上游的其余算子仍可调用库。

每个配置在同一固定前缀上预热一次、测四次，两对乱序与反序，取中位数。每次重建上下文避免跨配置复用执行图。仅计 llama_process 与同步，排除上下文创建、加载、校准和输出比较。只测预填充，未生成 16 个词元。每次与相同前缀上游的 151936 个末位置 logits 全量比较。单组测试调用同一动态库导出的实际内核，使用已有第零层首个 KV 组捕获输入。五个执行顺序种子，每次五轮预热和 25 轮有效测量，取各轮中位数再跨种子取中位数。参考包括捕获结果、FP32 和 FP64。误差门限严格小于 $10^{-4}$。

[消融记录](../../results/native/phase-m4.csv)中，blocked 将 joint 的每个等待移到提交之后，保持矩阵调用顺序、分块、缓冲区、线程分配和前台协助规则。该改变也可能改变运行时实际分工。sync128 同时改变分块和线程组织，不用它单独归因流水重叠。

| 512 词元 | 单组耗时 μs | 整模型预填充 ms |
|---|---:|---:|
| 上游 | — | 3526.3 |
| 库矩阵乘 + 向量 Softmax，流水 | 450.4 | 2519.5 |
| 库矩阵乘 + 标量 Softmax，流水 | 820.6 | 2592.0 |
| 原生矩阵乘 + 标量 Softmax，流水 | 971.9 | 2628.8 |
| 原生，立即等待 | 1249.2 | 2636.3 |
| 原生，同步分块 | 1392.8 | 2536.4 |

相同原生分块下，开启重叠单组为 1.285×，整模型预填充仅 1.003×。从库流水过渡到原生流水时，先替换 Softmax 增加约 72.4 ms，再替换矩阵乘增加约 36.8 ms。这是沿给定替换顺序的差值，有交互的可能。第一轮 NumPy 的矩阵参考计算报告浮点状态警告，归档的误差有限。随后改用不经优化矩阵乘的逐项 einsum 复核，两长度与捕获结果的 FP32 误差至多 $2.24\times10^{-7}$，FP64 至多 $1.48\times10^{-7}$。

## 把固定分块纳入求解

设 $G$ 个独立键值组，$W$ 个执行线程，模式 $s$ 每条通道占用 $c_s$ 个线程，一组的完整实测时间为 $t_s$。外层[选择器](../../compiler/folda/group_schedule.py)根据可同时处理的组数定价。

$$
L_s=\min(G,\lfloor W/c_s\rfloor),\qquad
\hat T_s=\left\lceil G/L_s\right\rceil t_s,\qquad
s^*=\arg\min_{s:L_s>0,\ L_s b_s\le B}\hat T_s.
$$

$b_s$ 为单通道分数工作区字节数，可选预算只限制该部分。同步为每通道一线程，流水为两线程。这里采用最大合法通道数，未建模共享带宽、线程等待、复制重排和不等长组。$\hat T_s$ 是组计算阶段的排序依据，不预测绝对整模型耗时。

[校准](phase_price.py)只使用原生单组输入，分别测固定 128 行同步、等块双缓冲流水 wave、变块流水 joint。每种方案先验地位相同。三个顺序种子，每个五次预热、25 次正式测量。校验不通过的计划不可选。$G=1$ 时两个长度都选 wave。$G=8,W=4$ 时，512 词元的 sync128、wave 和 joint 单组时间约为 1.361、0.960、0.982 ms。前者两轮完成整层，其余需要四轮。预测组计算阶段分别为 2.722、3.840、3.929 ms，模型因此选择 sync128。若两线程流水要在这一近似下获胜，单组要快过同步两倍。128 词元也选 sync128。两长度含参考计算的离线校准分别约 35.6、367.0 ms，求解分别约 31.5、25.0 μs。

### 冻结策略后复测

[注入脚本](../pipeline/inject.py)接收设备校准生成的策略，校验计划清单散列、后端、组数和线程配置，将 `FOLDA_PIPELINE=auto` 分派到实际执行的计划。校准以后重新编译调度表，ggml-cpu 和 ggml-blas 两个动态库的 SHA-256 与初测相同。独立测试在同一模型和前缀上换用新的计时样本。它没有检验未见模型、长度或设备的泛化。选择器设计参考了前一轮现象，校准程序不读取整模型计时。

[两轮结果](../../results/native/phase-selection.csv)的单位为毫秒。每轮每种配置一个预热、四个有效预填充。二次启动复用冻结策略和同一二进制，没有重新选择。

| 轮次 | 输入 | 上游 | 固定同步 | 变块流水 | 等块流水 | 自动 | 上游 / 自动 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 首测 | 128 | 949.0 | 823.3 | 840.1 | 840.6 | 822.8 | 1.153× |
| 复测 | 128 | 958.2 | 830.6 | 846.8 | 847.1 | 830.4 | 1.154× |
| 首测 | 512 | 3517.1 | 2534.6 | 2630.6 | 2641.7 | 2534.2 | 1.388× |
| 复测 | 512 | 3527.9 | 2535.9 | 2627.6 | 2642.1 | 2537.1 | 1.391× |

自动与手动同步走同一计划，中位时间差均小于 0.07%。相对强制变块流水，复测改善约 2.0% 和 3.6%。这部分才是改变选择带来的差异。相对上游的总加速还包含注意力重写、掩码处理和布局等。首轮 512 的变块流水一次出现 1818 个主要缺页，数据全部保留。复测所有正式区间均无主要缺页。两轮系统换入换出计数没有增加。两轮所有记录的首选词元一致，末位置全词表最大绝对误差低于 0.000043。没有测完整生成请求、TTFT 或 Decode。该路径不含多消费者投影降秩。

### 复现

在 M4 新工作目录准备当前代码、已核验的 [llama.cpp 与 Qwen3-4B FP32](../deployment/README.md) 以及 experiments/pipeline/inputs 的 128、512 首组 q/k/v/y 捕获文件。BASE 下需有 llama-src、qwen3-4b-f32.gguf、128.ids 和 512.ids。PYTHON 使用带 NumPy 的解释器。干净工作目录中依次执行以下命令。

```bash
export PYTHON=/absolute/path/to/python
bash benchmarks/native/phase_build.sh "$BASE"
bash benchmarks/native/phase_run.sh
VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "$PYTHON" -B benchmarks/native/phase_group.py
shasum -a 256 benchmarks/native/phase_group.py >> audit/manifest
bash benchmarks/native/phase_select.sh
bash benchmarks/native/phase_repeat.sh
```

第一次实验的编译及记录版本是 5c9280a。当前版增加选择、重放和 einsum 参考检查。初测与自动选择在同一个独立工作目录顺序执行。每个目录只写一次。重新校准时需要全新的工作目录。生成的 selection/policy.json 也可作为 inject.py 的第三个参数交给新的原生部署构建，运行时设置 FOLDA_PIPELINE=auto。当前策略特化到上述两种长度、8 个键值组和四线程，其他配置需重新测量与生成。单独设置环境变量不会为未注入策略的旧二进制添加自动选择。

在独立工作树用 `python -B benchmarks/native/phase_report.py RAW/audit` 和 `python -B benchmarks/native/phase_selection_report.py RAW` 依次导出，两次运行目录为 RAW/selection 与 RAW/repeat/selection。无参数执行从公开归档复算。归档不含模型、词元、完整服务日志或输出向量，仅含计时、误差上界、调度标记、校准记录和构建摘要。
