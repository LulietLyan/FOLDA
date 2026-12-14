# FOLDA

**Fused Operator Lowering and Data Layout Optimization for Arm CPUs**

面向 Arm CPU 的融合算子代码生成与数据布局优化。

FOLDA 是一个研究型编译器。它从算子描述或 PyTorch FX 计算图出发，识别可合并的投影、逐元素运算和归约，生成 C++ 内核或调用矩阵库。研究重点是完整算子的执行时间。

## 快速开始

在仓库根目录使用 Python 3.10 或更新版本。以下命令仅依赖标准库，可在 x86 或 Arm 主机上执行。

```bash
python3 -B -m unittest discover -s compiler -p 'test_*.py'
PYTHONPATH=compiler python3 -B -m folda examples/attention.json output/attention
PYTHONPATH=compiler python3 -B -m folda examples/mixed.json output/mixed
```

输出目录中的 `functions.inc` 保存生成的 C++ 函数和入口表，`metadata.json` 记录所用计划。原生构建需要与目标架构匹配的工具链、头文件和库。

| 目录 | 用途 |
|---|---|
| [compiler](compiler/README.md) | 编译流程、输入约束和测试 |
| [compiler/folda](compiler/folda/) | 算子描述、FX 图变换、投影与归约 |
| [compiler/arm_cpu](compiler/arm_cpu/) | SME 与 NEON 代码生成、布局和阶段切换 |
| [examples](examples/) | 注意力、SwiGLU 和阶段切换示例 |
| [benchmarks/kernelbench](benchmarks/kernelbench/README.md) | Apple M4 上的 Level 2 前向、覆盖率及数值校验 |
| [benchmarks/wave](benchmarks/wave/README.md) | 由分块依赖生成顺序、等待和可变大小的临时地址 |
| [benchmarks/lifetime](benchmarks/lifetime/README.md) | 共享临时空间、异步读取与三路投影 |
| [benchmarks/gqa](benchmarks/gqa/README.md) | 可见区间分块、分数存储活跃期和异构流水 |
| [benchmarks/linux](benchmarks/linux/README.md) | 跨 CPU 的 OpenBLAS 基线与投影归约实验 |

## 评测与边界

Apple 的矩阵基线为 Accelerate。非 Apple 的 Linux Armv8 和 Armv9 目标统一选用 OpenBLAS，记录实际派发内核。计算图层面对照 TorchInductor 和 TVM Relax，稀疏计算另设 Scorch 对照。测量区分编译、静态权重准备、首次调用和稳态延迟。使用外部库和框架回退时单独标记。

SME 专用代码已在 Apple M4 验证。Linux 可移植归约实验已在 x86-64 验证，非 Apple Arm 真机数据待补充。不同平台的实现覆盖范围有所不同。当前仅处理受支持的推理图，静态参数改变后需要重新准备。

[从多个消费者反推投影计算的实验](compiler/folda/demand.py)使用同一套系数传播规则处理稠密和稀疏权重。当前只在显式调用时启用。[对照与复算](benchmarks/linux/README.md#additional-compiler-comparisons)包含 100 题适用性筛查、数值失败与合成算例。

[MIT 许可证](LICENSE) · [第三方代码归属](compiler/NOTICE.md) · [KernelBench 许可证](benchmarks/kernelbench/LICENSE.KernelBench)
