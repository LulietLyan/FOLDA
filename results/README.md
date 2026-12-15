# 实验数据与复算

[项目概览](../README.md) · [运行新实验](../benchmarks/README.md) · [复算程序](verify.py)

本目录保存截至 2026 年 12 月 15 日的公开实验摘录。在仓库根目录运行以下命令，只需 Python 标准库。程序使用临时目录，不改写存档。

```bash
python3 -B results/verify.py
```

| 实验 | 公开数据可以核对的内容 | 仍需完整本地快照或重新测量的内容 |
|---|---|---|
| KernelBench | 从 237 份种子计时和误差重建 100 题主表、分组、失败和 SME 对照 | 实际输出张量、编译日志、汇编、前一批次的 `prior_*` 字段 |
| Qwen3-4B | 从每轮耗时、流式事件和逐层记录重建吞吐、延迟、各层与分段表。检查 4 个检查点的最大误差 | 逐元素权重、原始词表分数、进程资源日志 |
| 中间表示 | 从合格候选明细核对原图、最佳、自动选择的耗时和比值 | 每轮运行顺序、编译器运行日志和性能计数器原始读数 |
| 多消费者需求空间 | 核对两轮全部计时样本、校准目标、最小维度优先与最优候选 | 原始张量、权重、逐组校准样本、计时前后输出 |
| TorchInductor 九题对照 | 从进程耗时与双参考误差核对合格集合和速度比 | 首次编译、各轮计时与原生代码 |
| 其他对照 | 保留逐方法或逐组结果，见下方各节 | `verify.py` 未重建这些历史批次 |

## 论文评测

[一页版 PDF](paper/evaluation.pdf) · [完整前向](paper/performance.csv) · [消费者消融](paper/ablation.pdf) · [真实注意力](paper/attention.csv) · [实验说明](../benchmarks/paper/README.md)

主实验从 [60 份进程内案例记录](paper/main.jsonl)复算。设备检验从 [96 份校准与测试记录](paper/devices.jsonl)复算[两机结果](paper/transfer.csv)。验证程序检查每个输出的存档误差、共享输入、校准目标和选择，重新执行数值验证需要目标机器。深超正式实验使用 OpenBLAS 0.3.34，旧版本结果只作历史对照。

## 多消费者需求空间

[方法与解释](../benchmarks/demand_space/README.md) · [首轮计时](demand_space/samples.csv) · [首轮选择](demand_space/choices.csv) · [首轮汇总](demand_space/summary.csv) · [逐方向实验计时](demand_space/vectors/samples.csv) · [逐方向实验选择](demand_space/vectors/choices.csv) · [逐方向实验汇总](demand_space/vectors/summary.csv)

每行样本包含一个种子与方案的 15 次完整前向耗时，单位为纳秒。汇总表以微秒报告中位数，准备和搜索时间为毫秒。标签中的数字表示读者编号，组间用加号分隔。权重和输入张量未随仓库发布。[投影子矩阵](demand_space/weights.csv)和[注意力前缀](demand_space/attention.csv)的指纹用于在相同数据上重新检验。

### 深超复测

[实验报告](../benchmarks/demand_space/shenchao.md) · [跨平台对照](demand_space/shenchao/comparison.csv) · [计数器](demand_space/shenchao/counters.csv) · [复算脚本](../benchmarks/demand_space/compare.py)

[初筛](demand_space/shenchao/base/summary.csv)和[逐方向候选](demand_space/shenchao/vectors/summary.csv)使用 Linux 原生随机数。后续两次复测使用 M4 环境复建的相同输入，分别调用 [OpenBLAS 0.3.34](demand_space/shenchao/explicit/summary.csv) 和 [PyTorch 自带的 0.3.29](demand_space/shenchao/wheel/summary.csv)。各目录都保留独立种子、完整候选、选择开销和校验误差。

## KernelBench Level 2

[版本与源码哈希](deployment/kernelbench-source.json) · [任务清单](../benchmarks/kernelbench/catalog.json) · [各轮记录](deployment/seeds.jsonl) · [汇总代码](../benchmarks/kernelbench/summarize.py)

- [逐题表](deployment/level2.csv) 中 `route` 为生成方式，`backend` 为执行路径，`status` 为验证状态。`torch_ms`、`ms` 为原图和候选完整前向中位数，`prep_ms` 和 `first_ms` 单列。`wins` 为候选更快的种子数。
- 矩阵题种子为 127、331、659，每种子 8 轮，舍弃前 3 轮。卷积回退种子为 127、331。记录的 `graph` 仅表示是否完成图跟踪。时间原值为纳秒。
- 只有 `validated_ratio` 可用于合格加速统计。`ratio` 和[分组表](deployment/level2-groups.csv)的 `gmean_timed` 包括超差路径，留作诊断。回退项保持空白。`prior_*` 为上轮对照。`v1` 标记早期选取的 24 题。
- [四个失败案例](deployment/level2-failures.csv)的 `reason` 区分单精度、双精度或两者超差。[全原生对照](deployment/native-controls.csv)的 `ratio` 以 PyTorch 为基线，`vs_accelerate` 才是同后处理下的 Accelerate 耗时除以 SME 耗时。

## 联合调度与模型接入

[适用范围、完整数据与负面结果](../benchmarks/pipeline/README.md) · [调度方案](pipeline/plans.csv) · [算子对照](pipeline/operators.csv) · [服务请求](pipeline/requests.csv) · [整模型汇总](pipeline/model.csv)

运行 `python3 -B benchmarks/pipeline/report.py results/pipeline` 可从公开计时复算此批表格。`operators.csv` 的 `vs_joint` 表示该行方法的耗时除以联合方案耗时。`requests.csv` 中编号 0 是预热，`http_clean` 表示完整第二轮隔离复验。旧版上游数据保留如下，两批不交叉计算加速。

## llama.cpp 与 Qwen3-4B

[计时协议与版本](../benchmarks/deployment/README.md) · [绘图程序](../benchmarks/deployment/figure.py) · [公开字段导出](../benchmarks/deployment/export.py)

| 文件 | 读法 |
|---|---|
| [样本](deployment/formal/samples.jsonl) · [吞吐](deployment/formal/benchmark.csv) | `pp` 处理整个提示，`tg` 从给定缓存深度生成 16 步。每种设置两个进程各三轮，先求每词元耗时的进程内中位数，再跨进程取中位数，最后换算吞吐。 |
| [事件](deployment/formal/server/requests.jsonl) · [延迟](deployment/formal/latency.csv) | `events` 每项只保留相对时间戳与词元个数。每种长度排除 `request=0` 的预热。`subsequent_ms` 为每次请求的总时间减首词时间再除以 15，之后取中位数。 |
| [128](deployment/formal/profile/4-128.csv) · [512](deployment/formal/profile/4-512.csv) · [分段](deployment/formal/profile.csv) · [逐层](deployment/formal/layers.csv) | 四线程，对同一输入配对测量普通与插桩路径。前缀 3 个样本，后续 8 步共 24 个样本。分段占比各自取中位数，加和可能偏离 100%。 |
| [验证](deployment/formal/validation.csv) · [资源](deployment/formal/process.csv) | `abs32` 和 `abs64` 比较上游输出与两份参考，`dense_vs64` 单列另一份整段重算。`max_rss_bytes` 为整个进程峰值常驻内存，包含模型加载和预热。 |

## 中间表示与多平台实验

[推导与复现](../benchmarks/forms/README.md) · [M4 候选](forms/M4-detail.csv) · [Linux Arm 候选](forms/Linux-detail.csv) · [M4 汇总](forms/M4-summary.csv) · [Linux Arm 汇总](forms/Linux-summary.csv)

下表按行数、输入宽度、隐藏宽度、输出宽度排列。方括号内为第二路输入宽度。`chain` 读出连续投影，`norm` 先做均方根归一化，`cross` 额外需要两路投影的行内积，`branch` 还使用逐元素 ReLU。`narrow` 是隐藏宽度更小的 `norm`。

| 图 | Apple M4 · Accelerate | 深超 Linux Arm · OpenBLAS 0.3.34 |
|---|---|---|
| chain、norm | 256 × 1024 × 4096 × 64 | 96 × 192 × 1536 × 48 |
| cross、branch | 128 × 256 × 2048 × 64 [64] | 128 × 256 × 1024 × 64 [64] |
| narrow | 128 × 384 × 128 × 64 | 96 × 256 × 96 × 48 |
| reverse，第二路更宽 | 未测 | 96 × 64 × 1024 × 48 [256] |
| tail，非整齐尾块 | 未测 | 81 × 127 × 769 × 37 [83] |

单线程，种子 319、442、589、631、787。每进程 11 轮随机交错，舍前两轮。`base_us` 为无需静态变换的最快候选，`best_us` 为合格候选最低中位数，`auto_us` 为自动方案耗时。`regret_pct` 为自动相对最佳多用的时间百分比。`search_us`、`bind_us`、`setup_us` 分列搜索、绑定和准备。`crossover` 是估计的摊销调用数。`paired_*` 属于另一次 TorchInductor 交错实验，比较时只取同批数据。

[同公式复验](forms/M4-batch.csv)和[深超复验](forms/Linux-batch.csv)在相同权重、地址、原语和调用次序下比较自动与手写程序。`gain` 为手写耗时除以自动耗时。另见两台机器的[抵消输入](forms/M4-cancellation.csv)与[深超抵消输入](forms/Linux-cancellation.csv)。正常样本通过不构成普遍浮点误差保证。

### 其他平台与执行路径

- [独立九题对照](peers/inductor.csv)采用 [PyTorch 2.8.0 与 TorchInductor](../benchmarks/kernelbench/compare.py)，固定权重和形状，要求整图捕获。三个进程使用独立编译缓存，预热三轮，五轮随机交错。仅双方均通过时报告 `speedup`。六题常规投影后处理的几何平均为 1.030×，第 51 题为 43.69×。
- [矩阵乘法](peers/gemm.csv)以 `stage=accel` 的独立复测为准，计入输出分配和输入重排。静态权重已准备。
- [M4](peers/m4.csv)和[Xeon](peers/xeon.csv)使用独立的[多消费者变换](../benchmarks/linux/README.md)，各三进程、三轮预热、十五轮正式。`kb51` 的 `relax_dot` 手工提供压缩点积。`csr2` 为两个消费者共享一个非零概率 1% 的压缩稀疏行矩阵，输入 256 × 2048，权重 2048 × 2048。`steady_us` 为稳态延迟。
- [M4 协作等待](wave/m4-holdout.csv)与[Linux Arm 初筛](wave/linux.csv)的形状及向量化不同。`pair` 为被动等待，`assist` 允许等待线程分担尚未领取的行。见[协作协议](../benchmarks/wave/portable.md)。

## 编码器与数值压力测试

[索引变换](../benchmarks/indexed/README.md) · [编码器汇总](indexed/summary.csv) · [共用地址配对](indexed/paired.csv) · [选择结果](indexed/policy.csv) · [图](indexed/indexed.pdf)

`tiny`、`mini` 和 `albert` 分别指 BERT Tiny、MiniLM 与 ALBERT。局部前缀、整个编码器和共用地址的配对复测要分开报告。`bad_end` 为完整编码器超差数。重复批次可能包含同一输入，不能简单累加为独立样本数。额外预计算表会占用空间并增加准备时间。

[数值压力测试](../benchmarks/conditioning/README.md) · [方法明细](conditioning/detail.csv) · [汇总](conditioning/summary.csv) · [选择与消融](conditioning/policies.csv) · [图](conditioning/conditioning.pdf)

压力测试主动构造几乎抵消的输入，检查改变计算坐标后能否同时满足两份参考。`abstain` 表示未选出可接受的方案，不能计为成功。样本用于暴露误差，没有估计此类输入在真实模型中的发生概率。
