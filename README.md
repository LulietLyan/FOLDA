# FOLDA

**Fused Operator Lowering and Data Layout Optimization for Arm CPUs**

FOLDA 是一个面向 Arm CPU 的实验性编译框架，主要研究深度学习计算图中的算子融合、计算重写与数据布局优化。

框架关注计算图中间结果的必要性，以及如何根据后续算子的实际需求改变计算形式。在满足数值精度要求的前提下，通过代数变换、权重预计算和算子融合，减少不必要的计算与中间数据存储，并生成面向 Arm CPU 的原生代码。

## 实验结果

目前的实验主要涉及 KernelBench、llama.cpp 集成、计算图变换和跨平台性能测试。

| 实验 | 平台及结果 |
|---|---|
| KernelBench Level 2 | Apple M4，完成全部 100 个 CPU 前向测试，其中 33 个测试通过数值校验并实现部分代码生成。 |
| llama.cpp | Apple M4，Qwen3-4B，512 词元输入时，完整请求延迟由 7.031 s 降至 5.959 s。 |
| 计算图变换 | 归一化投影实验中，相较于相同矩阵库执行原始计算图，Apple M4 和 Linux Arm 分别获得 5.12× 和 6.40× 加速。 |

上述结果来自不同实验路径，具体测试条件、数值校验和性能数据见 [实验结果](results/README.md)。

## 算法与实现

### 计算图分析与变换

FOLDA 从计算图中分析算子之间的数据依赖关系，并根据后续计算对中间结果的实际需求，寻找等价的计算表示。

例如，对于连续线性投影：

\[
H=XB,\qquad Y=HC
\]

当权重固定且只需要最终输出 \(Y\) 时，可以预先计算 \(BC\)，将原计算过程改写为：

\[
Y=X(BC)
\]

该变换消除了中间张量 \(H\) 的生成及存储。

对于包含额外消费者的计算图，框架需要进一步判断变换是否仍然成立。若其他算子需要访问中间张量的逐元素信息，则不能直接采用上述变换。

### 编译与代码生成

当前实现包含以下部分：

- **计算图分析**：基于 PyTorch FX 提取算子及其依赖关系。
- **计算表示搜索**：分析中间结果的等价表示，并评估相应的计算与存储成本。
- **算子变换**：对符合条件的计算子图进行局部替换。
- **Arm 代码生成**：根据矩阵运算、数据布局和目标指令集生成 C++ 代码。
- **运行时执行**：结合矩阵计算库和原生代码执行生成的计算任务。

此外，框架还包含面向分块计算的调度实验，用于研究任务依赖、临时存储和计算流水之间的关系。

目前，计算表示搜索与分块调度仍是相对独立的实验路径，尚未整合为统一的自动优化流程。

## 实验与评测

### KernelBench

使用固定版本的 KernelBench，在 Apple M4 上执行 Level 2 全部 100 个测试。评测包含完整前向计算、数值精度校验和运行时间测量。

候选实现需要同时通过单精度和双精度参考结果的误差检查。未通过校验的实现不计入有效性能统计。

详细结果：

- [逐项性能数据](results/kernelbench/level2.csv)
- [分组统计](results/kernelbench/level2-groups.csv)
- [数值失败记录](results/kernelbench/level2-failures.csv)
- [评测方法](benchmarks/kernelbench/README.md)

### llama.cpp

将 FOLDA 的计算路径接入 llama.cpp，对 Qwen3-4B 的输入处理阶段进行优化。

目前已覆盖全部 36 层的输入处理计算，逐词生成阶段仍使用上游实现。

实验分别测量首词延迟、完整请求延迟和输入吞吐，并对不同实现进行数值校验。

详细结果见 [Pipeline 实验](benchmarks/pipeline/README.md) 和 [实验数据](results/pipeline/)。

### 跨平台测试

在 Apple M4 和 Linux Arm 平台上测试计算图变换的性能，主要比较原始计算图、枚举得到的候选实现和自动选择的实现。

测试覆盖连续矩阵乘法、归一化投影、双投影及包含非线性分支的计算图。

所有性能比较均在相同设备、矩阵库和输入形状下进行。

详细数据见 [M4 实验结果](results/forms/M4-summary.csv) 和 [Linux Arm 实验结果](results/forms/Linux-summary.csv)。

## 快速开始

### 环境要求

- Python 3.10 或更高版本。
- 支持目标 Arm 指令集的 C++ 编译器。
- 对应平台的数学计算库。
- 完整计算图测试需要安装 PyTorch。

Python 代码生成和公开实验数据复算可以在 x86 或 Arm 平台上进行。实际运行生成的原生代码需要满足相应的目标平台要求。

### 运行测试

在仓库根目录执行：

```bash
# 检查公开实验数据
python3 -B results/verify.py

# 汇总 Pipeline 实验数据
python3 -B benchmarks/pipeline/report.py results/pipeline

# 编译器测试
python3 -B -m unittest discover -s compiler -p 'test_*.py'

# 部署相关测试
python3 -B -m unittest discover -s benchmarks/deployment -p 'test_*.py'
```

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
| `examples/` | JSON 格式的计算图输入示例。 |
| `benchmarks/` | 各项实验的构建、测试与评测程序。 |
| `results/` | 实验数据、性能对照、数值校验及可视化结果。 |
| [paper/](paper/README.md) | 论文材料、图表与数据。 |
| `output/` | 本地代码生成结果，不纳入版本控制。 |
| `experiments/` | 历史实验文件，不纳入版本控制。 |

## 相关文档

- [编译器实现](compiler/README.md)
- [计算表示搜索](benchmarks/forms/README.md)
- [Pipeline 实验](benchmarks/pipeline/README.md)
- [完整实验数据](results/README.md)

## License

本项目采用 MIT License。详见 [LICENSE](LICENSE)。

第三方代码及其许可证信息见 [NOTICE](compiler/NOTICE.md)。KernelBench 使用的许可证见 [LICENSE.KernelBench](benchmarks/kernelbench/LICENSE.KernelBench)。
