# FOLDA 评测入口

[项目概览](../README.md) · [公开结果与统计口径](../results/README.md) · [编译器](../compiler/README.md)

## 主评测

[论文评测](paper/README.md)将 M4 四方法对比、消费者数量消融和 Qwen3-4B 单组注意力压缩到[一页](../results/paper/evaluation.pdf)。[设备选择检验](paper/transfer.md)在深超使用 OpenBLAS 0.3.34。

| 目标 | 运行入口 | 输出 |
|---|---|---|
| 对固定任务集核对覆盖率、数值和完整前向延迟 | [KernelBench](kernelbench/README.md) · [Level 2 复测](deployment/kernelbench.sh) | 逐题主表、失败原因、独立原生对照 |
| 比较真实 Qwen3-4B 请求与跨平台注意力 | [生命周期与流水调度](pipeline/README.md) | 上游、自动方案、旧协作流水和固定同步分块 |
| 测量 Qwen3-4B 的上游部署性能 | [llama.cpp 构建与运行](deployment/README.md) | 输入与生成吞吐、请求延迟、分层耗时、词表分数误差 |

## 机制实验

| 研究问题 | 入口 | 主要对照 |
|---|---|---|
| 最小线性表示是否值得执行 | [多消费者需求空间](demand_space/README.md) | 成比例合并、先选维度再调度、自动分组、Qwen3-4B 精确秩 |
| 多个消费者共同需要哪些中间值 | [forms](forms/README.md) | 原图、枚举最佳、自动选择、手写和 TorchInductor |
| 改写计算坐标后能否控制误差 | [conditioning](conditioning/README.md) | 显式投影、坐标变换、校准与抵消输入 |
| 输入为离散索引时能预先计算哪些贡献 | [indexed](indexed/README.md) | 直接执行、部分表、完整表与整段编码器 |
| 多个读出能否消除完整投影 | [linux](linux/README.md) | Accelerate、OpenBLAS、TVM Relax 与 Scorch |
| 如何决定何时等待和复用临时区 | [wave](wave/README.md) · [可移植版本](wave/portable.md) | 被动等待、协作、不同槽数与地址复用顺序 |
| 如何推导异步读取的最后使用位置 | [lifetime](lifetime/README.md) | 多个投影共享工作区 |
| 如何组织分组查询注意力 | [gqa](gqa/README.md) | 可见区间、分数存储和流水执行 |

## 数据约定

保留各实验的原有代码入口和相对路径。新运行使用独立空目录，按对应协议保存种子、构建参数、硬件信息、原始计时和验证记录。`output/` 用于临时构建与下载，`experiments/` 用于本地归档，`results/` 仅收录筛选后的公开数据与图表。涉及远程执行的脚本依赖运行者已配置的主机别名或集群作业环境。

从新克隆的仓库核对已有结果，可直接运行 `python3 -B results/verify.py`。各实验目录中接收 `experiments/...` 的汇总命令需要先生成相应原始记录。
