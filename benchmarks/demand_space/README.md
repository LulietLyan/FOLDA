# 多消费者共同需要多少信息

[数学定义与证明](../../paper/theory.md) · [TASO、Mirage、Prism 对照](../../paper/related.md) · [精确消元](../../compiler/folda/demand_space.py) · [FX 原型](../../compiler/folda/demand_groups.py) · [双平台汇总](../../results/demand_space/comparison.csv) · [Armv9 联合决策与分组下界](joint.md) · [M4 固定 FOLDA 计划后的算子优化](fixed.md) · [分块分析](tiles.md)

**结论。** 冻结的四个读者即使两两都不成比例，仍可能只需两个线性读数。两组较大合成图在 Apple M4 上分别获得 1.25×、1.23× 加速，在[深超与 OpenBLAS 0.3.34](../../results/demand_space/arm/summary.csv)上分别获得 1.13×、1.12× 加速。比较对象已经可以自由分组并逐方向计算。在这两个大形状上，先取最小维度再选执行方式也取得相同结果。Qwen3-4B 的真实样本则暴露了精确降维的限制。尚无依据把这项收益推广到整模型，或主张联合搜索优于分阶段优化。

## 变换范围

```text
冻结线性层 h = Wx+b
    ├── 读者 0 ─┐
    ├── 读者 1 ─┤  demand.py 逆向传播仿射系数，得到 Ah+c
    ├── 读者 2 ─┤  预计算 P = AW，偏置 d = Ab+c
    └── 读者 3 ─┘
            ↓
      对各读者子集 G 证明 P[G] = B[G] P[J]，J 为独立行
            ↓
      直接读 G 或先读 J 再用 B 恢复 G
            ↓
      各组可一起做矩阵乘法或逐行做矩阵向量乘法
            ↓
      汇总组代价，求解分组，恢复偏置、原顺序和输出形状
```

这里的秩是独立方向的个数。原型在显式调用时才改写，默认 `compile_demands` 的行为不变。`observations` 和 `attention_observations` 是数学分析入口，尚未自动从 FX 图中提取非线性读者。

```python
from folda.demand import compile_demands
from folda.demand_groups import ReadoutSearch

with torch.inference_mode():
    graph = compile_demands(gm.eval())
    if graph is not None:
        search = ReadoutSearch(graph.folda_statistics, vector_plans=True)
        _, plan = search.choose(search.macs)
        graph.folda_statistics = search.build(plan)
```

示例中的 `gm` 为已冻结的 PyTorch FX 图，选择依据是乘加次数。[实验驱动](run.py)另用独立输入计时并按相同的分组算法选择。输入须为连续的 CPU FP32 二维张量。只允许在可重结合、已复验输出的推理实验里使用。当前未对任意输入证明浮点误差上界。

## 共享表示的分阶段对照

固定隐藏宽度 128，四个读者逐列乘权、加偏置并取行均值。`two` 的系数为 $(a,b,a+b,a-b)$，`full` 为 $(a,b,c,d)$。系数用小整数除以 2 的幂构造。所有候选只转换一次输入。`d` 直接做整组矩阵乘法，`b` 先求独立行再恢复，`v` 和 `s` 分别用逐方向矩阵向量乘法执行上述两种表示。

下表为 [M4 完整前向](../../results/demand_space/m4/summary.csv)，单位为微秒。这组实验与论文主表使用不同的种子和计时轮数，不能混合统计。

| 图与 $m\times k$ | 候选数 | 整组 d | 整组 b | 整组 v | 整组 s | 最佳未压缩 | 最佳固定 | 先限最小维度 | 自动选择 | 逐种子命中最快 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| two 32×1024 | 45 | 28.416 | 29.084 | 30.542 | 27.500 | 28.416 | 27.500 | 27.500 | 27.500 | 4/5 |
| two 128×4096 | 45 | 140.375 | 140.709 | 112.333 | 90.000 | 112.333 | 90.000 | 90.000 | 90.000 | 5/5 |
| two 256×2048 | 45 | 137.458 | 139.166 | 111.750 | 91.125 | 111.750 | 91.125 | 91.125 | 91.125 | 5/5 |
| full 128×4096 | 35 | 140.708 | — | 113.083 | — | 113.083 | 113.083 | 113.083 | 113.083 | 3/5 |

- `two` 的两个大形状相对各自最佳未压缩固定方案快 1.248× 和 1.226×。即使每个种子事后单独选最快未压缩方案，配对速度比仍分别为 1.223–1.257×、1.223–1.241×。这组对照在相同逐方向原语下区分了计算消除与改变矩阵形状的收益。
- 较小的 `two` 有一次输给未压缩方案。`full` 没有线性冗余，同样可以靠改变执行方式从 140.708 降至 113.083 µs。没有硬件事件证据可进一步归因。
- 将同一份校准表先限制到总读数最少的候选，再按校准时间选方案。M4 的 20 次与联合选择完全相同。深超有 [16/20 次相同](../../results/demand_space/arm/summary.csv)，四次差异都在小输入。两阶段对照是复算策略，未独立测量它的编译开销。

### 测量和复算口径

Apple M4，24 GiB，macOS 26.4，Python 3.9.6，PyTorch 2.8.0，单线程推理。每个种子独立启动进程，形状和方法顺序打乱。校准用另一输入，先预热 3 次再取 7 次孤立组耗时的中位数。每个完整图预热 3 次后取 15 次中位数，再取五个种子的中位数。计时包含输入转换、所有读者、恢复、偏置、输出整理和框架调用，排除图跟踪、准备、校准和候选切换。固定最佳按同一标签跨种子的中位数选，逐种子最快允许每次事后换策略。两者仅限已枚举候选。五个种子不足以推断跨机器或跨模型的统计稳定性。

两台设备各有 890 条方法与种子记录，与 FP32、FP64 参考的最大绝对误差均小于 $1.2\times10^{-7}$，检查阈值为严格小于 $10^{-4}$。[深超硬件事件](../../results/demand_space/counters.csv)来自独立测量，不能直接解释 M4 的性能。

[M4 准备记录](../../results/demand_space/m4/choices.csv)中，128×4096 的 `two` 原图准备中位数为 0.875 ms，精确分析 54.172 ms，校准含候选构造和动态规划 22.089 ms，另计按乘加数搜索 0.388 ms。按每次节约 22.333 µs 粗估，仅分析加校准约需 3,400 次复用才能摊平，假设对照没有这两项花销。尚未计入图跟踪和最终模块装配，短请求不能直接套用稳态加速比。没有在这组新图上运行外部图编译器或单独调用 Accelerate。

## Qwen3-4B 的两道限制

**冻结权重。** [权重记录](../../results/demand_space/weights.csv)覆盖第 0、17、35 层。逐张量核验 BF16 原始位模式后，对最大可能阶数的首个方形子矩阵在素数 65521 下验证可逆。12 个子矩阵均通过。数值逆只用来提出候选，NumPy 矩阵乘法出现过运行时警告。最终逐项使用 64 位整数点积检验模乘积为单位矩阵，点积上界小于 $2560\cdot65521^2$，没有根据浮点阈值判秩。

| 需恢复的原始投影 | 形状 | 三层实测秩 | 对任意输入的含义 |
|---|---|---:|---|
| K 与 V 上下拼接 | 2048×2560 | 2048 | 两者联合没有可删除的线性读数 |
| Q | 4096×2560 | 2560 | 可直接保留输入，线性表示无法再窄 |
| 前馈门控、上投影分别取秩 | 各 9728×2560 | 各 2560 | 恢复任一路已经需要全部输入方向 |

**只要求最终注意力头输出。** 对[首层首个键值组](../pipeline/README.md)的真实 FP32 键和值做[精确检验](attention.py)。固定每个因果前缀的键和值，允许一个查询头的 128 维查询独立任取。128、512 词元两份抓取中，分别有 8,128 和 130,816 个不同的无序键对和。各前缀所需线性查询维度恰为 $\min(t-1,128)$，$t$ 是当前可见词元数。512 词元样本从第 129 个词元起已满秩。详见[推导与可降维反例](../../paper/theory.md)及[数据指纹](../../results/demand_space/attention.csv)。

这个结论针对固定键值和全空间查询，不涵盖真实前驱限制下的可达集合、跨头输出投影、任意非线性编码或近似方法。它不限制按块计算、避免物化概率矩阵或优化存储流量。两项检查均未改变 llama.cpp 推理，也没有新增真实模型加速证据。

## 复现

在仓库根目录运行 `python3 -B results/verify.py`。计时表可以用标准库复算。重新检查 Qwen 秩证据需要部署权重或输入张量。

1. 在空目录放入 `compiler/` 与 `benchmarks/`。M4 设置 `PYTHON` 后执行 `bash benchmarks/demand_space/run.sh`。用相同 PyTorch 环境、单线程配置运行 `mkdir synthetic` 和 `python3 -B benchmarks/demand_space/fixtures.py synthetic > synthetic/fixtures.csv`，对比[输入指纹](../../results/demand_space/fixtures.csv)。原始 M4 计时未逐次保存输入散列，此清单由原环境和种子重建。
2. 深超按[提交说明](../README.md)构建 OpenBLAS 0.3.34。在构建目录下新建子目录，放入源码、站点环境脚本与 `synthetic/`。将 [openblas.sh](openblas.sh) 复制为 `donau.sh` 后提交。单独核对动态链接符号，不把跟踪时间计入性能。
3. 导出两侧的计时与计数器。将实际归档路径代入下面的命令，使用新的输出目录。保留原始日志、绑定记录、校验和与编译参数。

```bash
python3 -B benchmarks/demand_space/report.py output/check/m4 /path/to/m4/raw
python3 -B benchmarks/demand_space/report.py output/check/arm /path/to/arm/explicit/raw
cp /path/to/arm/explicit.csv output/check/events.csv
cp /path/to/synthetic/fixtures.csv output/check/
python3 -B benchmarks/demand_space/compare.py output/check --export
python3 -B benchmarks/demand_space/weights.py /path/to/deployment > output/weights.csv
python3 -B benchmarks/demand_space/attention.py /path/to/pipeline > output/attention.csv
```

权重检验依赖 NumPy、[部署基线](../deployment/README.md)的 `llama-src/gguf-py`、`weights.json` 和 `qwen3-4b-f32.gguf`。注意力检验使用 [capture.cpp](../pipeline/capture.cpp) 生成的 `inputs/` 和 `inputs.sha256`。
