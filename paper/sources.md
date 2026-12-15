# 初稿文献核对记录

2026-12-15，配合[此前对照](related.md)使用。正文引用已发表版本或指定技术报告。下文定理、算法及图号按实际阅读的文件给出。

## 检索与复核

复用工作区 `proposals/arm-fusion-search/` 的 `demand-space/`、`compiler-25-26/`、`observables/`、`reduction/` 以及 `references/` 中的原文和源码。新增检索只用 [paper-search CLI](https://github.com/openags/paper-search-cli/tree/bc4ed7403271f48b2fe2f0eed35c8f80bef0b138)。在 `demand-space/` 下保留 `manuscript.txt`、`manuscript-checks.txt`、`manuscript-retry.txt` 及同名目录下的原始 JSON 和日志。复跑时选择新目录。

```sh
python ../observables/search.py crossref,openalex,dblp replay-main manuscript.txt
python ../observables/search.py crossref replay-checks manuscript-checks.txt
paper-search download --source arxiv -o replay-papers 2505.09388
paper-search download --source arxiv -o replay-papers 1609.07843
```

首批 15 题检索编译系统、基准和数学先例，第二批 8 题追查精确分解、图替换、公共子表达式及无损压缩。OpenAlex 返回 429，DBLP 未返回结果。Crossref 的两条限流查询按原词重试成功。共 276 条 Crossref 返回记录，按小写 DOI 去重后 270 条，包含无关结果。对入选文献核对原文或摘要、出版页和已知 DOI 的登记信息。以上是定向复核，不能由此排除其他等价实现。

## 可核对的差异

| 引用与定位 | 对论文论断的约束 |
|---|---|
| [TASO](https://doi.org/10.1145/3341301.3359630) 算法 1–2、图 8，[枚举源码](https://github.com/jiazhihao/TASO/blob/f11782c4db180ad7d1e7ff7f4bb82e574ac3b6b8/src/generator/generator.cc#L1278) | 图指纹筛选和替换验证有不同职责。固定权重子图可预计算。 |
| [Mirage](https://www.usenix.org/conference/osdi25/presentation/wu-mengdi) 算法 1、定理 1–2，[验证源码](https://github.com/mirage-project/mirage/blob/12b0502caffe35a97fbb54616843bc1b644a7aff/src/search/search.cc#L521) | 多层图搜索结合抽象表达式剪枝和概率验证。剪枝保证受公理约束。USENIX 网页导出的页码与论文不符，采用正式 PDF 页脚 221–238。 |
| [Prism](https://arxiv.org/abs/2604.15272v1) 定义 2.1–2.2、表 1，[Cleave](https://arxiv.org/abs/2610.07742v1) 算法 1 | Prism 的符号映射需要对全部合法并行参数成立，已有结合律和分配律。Cleave 将代数搜索与具体调度分开。这两项按预印本引用。 |
| [SPORES](https://arxiv.org/abs/2002.07951) 定理 2.3、图 8，[SystemML](https://doi.org/10.14778/3229863.3229865) 图 9(c,d) | 前者对其线性代数表达式给出关系等式完备性及饱和搜索。后者融合共享输入的多个归约。冻结特定权重后出现的行关系需要单独说明。 |
| [STENSO](https://doi.org/10.1109/CGO68049.2026.11395198) 题录、[候选制品](https://github.com/danielbonkowsky/STENSO-Artifact/blob/b1103fbae0b2a52f1bb6f920030dab8eb1688f7c/stenso/synthesis.py#L601) | 成本引导的符号合成已有先例。未确认源码与正式制品完全一致，未作同预算复现。 |
| [Cheng 等](https://doi.org/10.1137/030602678) 出版摘要，[Li 等](https://arxiv.org/abs/0912.4742) 定义 3.1，[Lee 等](https://arxiv.org/abs/1501.00077) 定理 1 | 原矩阵子块分解、线性查询的行空间恢复和有限域旁信息最小秩已有先例。FOLDA 的行选择没有良态保证。 |
| [Zahm 等](https://arxiv.org/abs/1801.07922) 命题 2.5–2.6，[Ressi 等](https://arxiv.org/abs/2209.07475) 定理 1–2，[Brunner 等](https://arxiv.org/abs/1908.04211) §3 | 分别处理向量函数的梯度降维误差、成比例神经元的精确合并和注意力权重的可识别性。注意力概率的可识别性与查询编码宽度是不同问题。 |
| [FlashAttention](https://arxiv.org/abs/2205.14135) 算法 1，[MPK](https://www.usenix.org/conference/osdi26/presentation/cheng) 定义 4.1–4.2、算法 1，[MLIR](https://mlir.llvm.org/docs/Bufferization/) One-Shot Bufferize | 分别解释分块归一化、任务事件和原地缓冲区复用。MPK 署名中的两位 Zihao Ye 分属不同机构，按原文保留。MLIR 文档采用访问年。 |
| [DAN-Scheduler v1](https://arxiv.org/abs/2607.17422v1)、[LATTICE v3](https://arxiv.org/abs/2607.17422v3) 算法 1–3 | 同一预印本更名且作者表更新，只引用 v3。三阶段分别处理拓扑顺序、内存安排和关键路径。 |

## 基准与软件

[KernelBench](https://proceedings.mlr.press/v267/ouyang25a.html) 的原始任务集与[本项目的 CPU 协议](../benchmarks/kernelbench/README.md)分别核对。[PyTorch 2](https://doi.org/10.1145/3620665.3640366) 使用 ASPLOS 题录，实际版本据本项目实验记录。[llama.cpp](https://github.com/ggml-org/llama.cpp/tree/0da2b846c5ab3a009f8ee022e065c95a3c4f4ac4) 按提交引用。[Qwen3 报告](https://arxiv.org/abs/2505.09388v1) 采用首页署名 Qwen Team，§2 表 1 给出 4B 和 8B 的层数、头数及嵌入共享差异。[WikiText-2](https://arxiv.org/abs/1609.07843v1) 按发布数据的作者稿表 1 引用。具体输入和请求参数见[部署协议](../benchmarks/deployment/README.md)。
