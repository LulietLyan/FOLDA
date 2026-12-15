# 多个索引汇合后的归一化与线性读出

[实验及反例](../../results/README.md#编码器与数值压力测试) · [变换](../../compiler/folda/indexed.py) · [图分析](../../compiler/folda/indexed_graph.py) · [测试](../../compiler/test_indexed.py)

## 一个可以推导的程序族

研究对象是推理时权重不变、由多个索引向量相加、逐行 LayerNorm、若干仿射路径构成的子图。仿射映射指 $x\mapsto xW+b$。令 $s=\sum_j E_j[i_j]$ 是宽度 $d$ 的行，$P=I-\mathbf 1\mathbf 1^\mathsf T/d$，$D=\mathrm{diag}(\gamma)$。LayerNorm 先减去行均值，再除以正则化标准差，最后逐分量缩放并平移。

$$
r(s)=(\lVert sP\rVert^2/d+\epsilon)^{-1/2},\qquad
x=r(s)sPD+\beta.
$$

从每个需要交付的输出逆向沿仿射边合成。连续两边 $(A,a),(W,b)$ 合成为 $(AW,aW+b)$。将叶子路径拼为 $(U,v)$，所有这些读出的值为

$$
z=xU+v=r(s)\sum_j T_j[i_j]+c,\quad
T_j=E_jM,\quad M=PDU,\quad c=\beta U+v.
$$

因此每个分支只需存它对读出分子的贡献。只需对 $DU$ 的各列减去列均值即可形成 $M$。偏置 $c$ 保留在缩放之外。归一化的分母包含交叉内积，不能把各项分别归一化。若某个中间输出同时被要求交付，当前实现保留其显式路径。例如 ALBERT 的 $h=xA+a$ 还要供残差相加，必须计算。三条查询、键、值投影可以跳过对 $h$ 的再次乘法。普通 BERT 的 $h=x$。这两种图由同一组等式覆盖。

**两维例子。** 取词行 $(3,1)$，位置行 $(1,0)$，增益 $(2,1)$，平移为零，读出列 $(1,2)^\mathsf T$，偏置 5。此时 $DU=(2,2)^\mathsf T$，去均值后整列为零，任何词和位置都读出 5。改读出列为 $(1,0)^\mathsf T$ 后，$M=(1,-1)^\mathsf T$。词贡献为 2，位置贡献为 1。合成行 $(4,1)$ 的方差为 2.25，最终读出 $3/\sqrt{2.25+\epsilon}+5$。位置改成 $(0,1)$ 时词贡献仍为 2，位置贡献变为 −1，方差变为 0.25。后一个例子也说明同一尺度不能固定在词表里。

**空间与工作量。** 单个固定句段下，词表大小 $V$，位置数 $P_0$，读出宽度 $q$。直接枚举所有词与位置的组合需要 $VP_0q$ 个值，分离存储只要 $(V+P_0)q$ 个值加偏置与索引。MiniLM 的 $V=30522,P_0=512,q=1152$，前者单精度约 72.0 GB，后者约 143 MB。相对于直接乘法，完整表省去每行约 $2dq$ 次在线浮点运算，但每行需要取两个宽度为 $q$ 的向量。直接乘法本身不需要两种表，不能把与巨大组合表的差异当成对正常实现的节省。

## 实现边界

- `infer` 在 PyTorch FX 图上从输出回溯，按节点类型检查共享的归一化和索引之和，返回需要保留的输出与拼接的仿射读出。拒绝中间非线性、会修改表的 max_norm、训练态和未覆盖的节点。仅支持此处的纯函数子图。要求调用方显式确认冻结和允许重结合。数值测试不构成任意输入上的浮点等价证明。
- [图核对](check_graph.py)使用检查点的真实模块手动划定区域。图分析保留三个独立的索引。实际原生实验用固定句段 0，将句段向量预加到位置表后再投影。原生驱动直接读出已导出的参数，未把整个模型自动编译成原生代码。图核对在导出机运行，耗时与 M4 分列。
- [C++](kernel.cpp) 仅处理批量为 1、位置从 0 连续递增、无填充的 CPU 单精度输入。层归一化用 NEON，矩阵乘法用 Accelerate。`direct` 保留原投影链，查询、键、值已合并为一次矩阵乘法。`compose` 先合并 ALBERT 静态矩阵。`full` 使用所有词和位置的贡献表。`512` 用校准语料出现次数最高的 512 个词，未命中的归一化行聚集后走一次稠密乘法并散回。`eager` 是 PyTorch 函数对照，分别计算三个读出。每个候选都交付连续的残差和三路投影。所有静态合成用双精度，入表转单精度。原生接口只供配套脚本调用，裸指针不做越界保护。
- 双参考比较使用各自精度的未改写计算。每个被检验的张量中，最大绝对误差对两份参考都须严格小于 $10^{-4}$。不以相对误差、平均值或任务分数替代。完整模型范围是所有编码层最后的隐藏状态，不含分词、池化、任务头和网络时间。MiniLM 只测底层编码器。
- `choose` 对三种调用次数假设，在校准集淘汰任一检查失败的原生候选，再最小化前缀中位时间加一次准备时间除以调用数。无合格项返回空。没有利用测试请求重新选法。词频与该轮校准共用样本，可能高估常用词收益。搜索报告另列一次各候选准备、校验和计时开销。此处静态字节是生成的表、偏置、索引及必要的合成矩阵，没有计入输入模型、通用工作区和临时双精度内存，也不等同于峰值内存。

## 复算现有记录

在 FOLDA 根目录执行。数据和图位于本地实验快照。前三个复算脚本仅需 Python 标准库，图使用 Matplotlib。

```sh
python -B -m unittest discover -s compiler -p 'test_*.py'
python benchmarks/indexed/verify.py experiments/indexed
python benchmarks/indexed/summarize.py experiments/indexed
python benchmarks/indexed/compare.py experiments/indexed
python benchmarks/indexed/figure.py experiments/indexed
```

## 重新导出与实机复现

使用独立的工作副本，避免重新导出覆盖原始记录。导出环境为 PyTorch 2.8.0、Transformers 4.48.3、tokenizers 0.21.4、safetensors 0.8.0、sentencepiece 0.2.3、pyarrow 25.0.1、NumPy 2.2.6。将 compiler 加入 PYTHONPATH。下载程序只取指定版本的数据和安全张量文件，不运行远端模型代码。数据来源与许可沿用各仓库规定。

```sh
python benchmarks/indexed/fetch.py output/trained
python -B benchmarks/indexed/prepare.py
python -B benchmarks/indexed/fresh.py
python -B benchmarks/indexed/check_graph.py
python -B benchmarks/indexed/audit.py
```

在 M4 的空目录放入本次导出的 `output/trained/export/*`、`experiments/indexed/inputs/*.ids.json` 和 `*.fresh.json`，以及本目录的 kernel.cpp、bench.py、stream.py、paired.py、layout.py、四份 shell 脚本和 [indexed.py](../../compiler/folda/indexed.py)。用环境变量 `PYTHON` 指定装有 PyTorch 2.8.0 的解释器，默认使用 `python3`。本次为 3.9.6。TorchScript 序列化的字节可能在重新导出时变化，先核对原始下载的内容哈希与图审计，再为新导出生成传输清单。只加载可信的本地导出。以下命令在新目录运行，按顺序重新编译，避免并发争用。

```sh
shasum -a 256 *.pt *.jit *.ids.json > data.sha256
shasum -a 256 *.fresh.json > fresh.sha256
for name in mainM4 streamM4 pairedM4 layoutM4; do
    mkdir "$name"
    cp *.sh *.py *.cpp *.sha256 "$name/"
    (cd "$name" && ln -s ../*.pt ../*.jit ../*.ids.json ../*.fresh.json .)
done
(cd mainM4 && bash run.sh main) &&
(cd streamM4 && bash stream.sh) &&
(cd pairedM4 && bash paired.sh) &&
(cd layoutM4 && bash layout.sh)
```

`stream.sh` 会等相邻的 mainM4 完成。`preview` 是早期版本，只用于保存探索轨迹。快照内的代码与记录哈希对应，现行源码在实验后另加强了索引类型检查。公开检查点、导出模型及依赖缓存保存在忽略的 output 目录，未把它们放入迁移清单。
