# 补充实验与复算

主文图表、表格与逐次计时统一保存在 [paper/](../paper/README.md)。在仓库根目录运行 `python3 -B results/verify.py` 即可用 Python 标准库复算主文及本页的计时汇总。该命令检查归档的误差值，重新计算模型输出仍需要权重和输入。

当前 Apple M4 GEMM 体积扫描保存在 [gemm/](gemm/summary.md)。复算命令为 `python3 -B benchmarks/gemm/summarize.py`。

## 原生执行与自动选择

[布局与迁移](../benchmarks/native/transfer.md)提供[独立提示单层对照](native/transfer-layer.csv)、[重排分项](native/transfer-stages.csv)、[新长度扫描](native/transfer-holdout.csv)、[重复扫描](native/transfer-repeat.csv)和[整模型时间及回本次数](native/transfer-model.csv)。

| 问题 | 结果 | 复现说明 |
|---|---|---|
| 自动分块离实测最快有多远 | [逐长度](native/range.csv) · [对照图](native/range-gap.pdf) · [36 层预填充](native/range-prefill.csv) | [逐行分块](../benchmarks/native/range.md) |
| 共享投影如何编译到 Arm | [读数](native/readouts.csv) · [多分支](native/heads.csv) · [整图](native/graph-confirm.csv) | [分支](../benchmarks/native/heads.md) · [整图](../benchmarks/native/graph.md) |
| 原生矩阵乘法与流水各贡献多少 | [GEMM](native/gemm.csv) · [后端与流水](native/phase-m4.csv) · [旧三方案](native/phase-selection.csv) | [原生算子](../benchmarks/native/README.md) · [历史对照](../benchmarks/native/phases.md) |
| 真实服务包含哪些时间 | [4B](pipeline/stages.csv) · [8B](pipeline/qwen8/stages.csv) | [分阶段测量](../benchmarks/paper/README.md) |

全扫描与复测采用不同候选集合。预填充和完整请求分开统计，投影降秩不能解释注意力执行带来的变化。压缩归档保存逐次计时、误差上界和运行配置。

## 共享表示与分阶段对照

[实验方法和数值边界](../benchmarks/demand_space/README.md) · [双平台对照](demand_space/comparison.csv) · [输入指纹](demand_space/fixtures.csv)

| 平台 | 逐次计时 | 选择与准备开销 | 汇总 |
|---|---|---|---|
| Apple M4 | [样本](demand_space/m4/samples.csv) | [选择](demand_space/m4/choices.csv) | [结果](demand_space/m4/summary.csv) |
| 深超 Arm，OpenBLAS 0.3.34 | [样本](demand_space/arm/samples.csv) | [选择](demand_space/arm/choices.csv) | [结果](demand_space/arm/summary.csv) |

- 深超的[硬件事件](demand_space/events.csv)与[每次调用中位数](demand_space/counters.csv)来自单独的计数器实验。
- Qwen3-4B 的[权重](demand_space/weights.csv)和[注意力](demand_space/attention.csv)记录给出精确降维的限制。它们与主文的[注意力延迟](../paper/data/attention.csv)测量不同的量。

## 计算表示搜索

[实验与数值限制](../benchmarks/forms/README.md) · [M4](forms/M4-summary.csv) · [深超](forms/Linux-summary.csv)

归一化投影的 5.12× 和 6.40× 均相对同一矩阵库执行原图。对照同公式手写程序时，两者接近。公开表格保存候选中位数，逐轮复算见[实验说明](../benchmarks/forms/README.md)。

## KernelBench Level 2

[版本与源码哈希](kernelbench/kernelbench-source.json) · [任务清单](../benchmarks/kernelbench/catalog.json) · [各轮记录](kernelbench/seeds.jsonl) · [汇总代码](../benchmarks/kernelbench/summarize.py)

- [逐题表](kernelbench/level2.csv) 中 `route` 为生成方式，`backend` 为执行路径，`status` 为验证状态。`torch_ms`、`ms` 为原图和候选完整前向中位数，`prep_ms` 和 `first_ms` 单列。`wins` 为候选更快的种子数。
- 矩阵题种子为 127、331、659，每种子 8 轮，舍弃前 3 轮。卷积回退种子为 127、331。记录的 `graph` 仅表示是否完成图跟踪。时间原值为纳秒。
- 只有 `validated_ratio` 可用于合格加速统计。`ratio` 和[分组表](kernelbench/level2-groups.csv)的 `gmean_timed` 包括超差路径，留作诊断。回退项保持空白。`v1` 标记早期选取的 24 题。
- [四个失败案例](kernelbench/level2-failures.csv)的 `reason` 区分单精度、双精度或两者超差。[全原生对照](kernelbench/native-controls.csv)的 `ratio` 以 PyTorch 为基线，`vs_accelerate` 才是同后处理下的 Accelerate 耗时除以 SME 耗时。

## 联合调度与模型接入

[适用范围、完整数据与负面结果](../benchmarks/pipeline/README.md) · [调度方案](pipeline/plans.csv) · [算子对照](pipeline/operators.csv) · [服务请求](pipeline/requests.csv) · [整模型汇总](pipeline/model.csv)

运行 `python3 -B benchmarks/pipeline/report.py results/pipeline` 可从公开计时复算此批表格。`operators.csv` 的 `vs_joint` 表示该行方法的耗时除以联合方案耗时。`requests.csv` 中编号 0 是预热，`http_clean` 表示完整第二轮隔离复验。旧版上游数据保留如下，两批不交叉计算加速。

## llama.cpp 与 Qwen3-4B

[计时协议与版本](../benchmarks/deployment/README.md) · [上游与 KernelBench 图表](platforms.pdf) · [绘图程序](../benchmarks/deployment/figure.py) · [公开字段导出](../benchmarks/deployment/export.py)

| 文件 | 读法 |
|---|---|
| [样本](qwen/samples.jsonl) · [吞吐](qwen/benchmark.csv) | `pp` 处理整个提示，`tg` 从给定缓存深度生成 16 步。每种设置两个进程各三轮，先求每词元耗时的进程内中位数，再跨进程取中位数，最后换算吞吐。 |
| [事件](qwen/requests.jsonl) · [延迟](qwen/latency.csv) | `events` 每项只保留相对时间戳与词元个数。每种长度排除 `request=0` 的预热。`subsequent_ms` 为每次请求的总时间减首词时间再除以 15，之后取中位数。 |
| [128](qwen/profile-4-128.csv) · [512](qwen/profile-4-512.csv) · [分段](qwen/profile.csv) · [逐层](qwen/layers.csv) | 四线程，对同一输入配对测量普通与插桩路径。前缀 3 个样本，后续 8 步共 24 个样本。分段占比各自取中位数，加和可能偏离 100%。 |
| [验证](qwen/validation.csv) · [资源](qwen/process.csv) | `abs32` 和 `abs64` 比较上游输出与两份参考，`dense_vs64` 单列另一份整段重算。`max_rss_bytes` 为整个进程峰值常驻内存，包含模型加载和预热。 |
