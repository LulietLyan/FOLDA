# 测量与复现

在已安装 PyTorch 和 NumPy 的环境中，从仓库根目录运行 `python -B benchmarks/check.py`，会依次执行编译器测试、各实验测试和公开复算。只复算公开数据可执行 `python3 -B results/verify.py`。重新采样请为每次运行建立独立的空目录，避免覆盖归档。

| 研究问题 | 测量入口 | 结果与解释 |
|---|---|---|
| 当前 FOLDA GEMM 选择器相对 Accelerate 与 MpGEMM | [体积实验](gemm/README.md) | [M4 体积结果](../results/gemm/summary.md) |
| 自动分块离实测最快还有多远 | [求解与测量](native/range.md) · [只做选择](native/range.sh) | [逐长度](../results/native/range.csv) · [预填充](../results/native/range-prefill.csv) |
| 多分支投影如何选择共享宽度和执行方式 | [联合编译](native/heads.md) | [执行与复用](../results/native/heads.csv) |
| 多个区域如何分配计算和临时空间 | [FX 图求解](native/graph.md) | [整图复测](../results/native/graph-confirm.csv) |
| 原生读数、矩阵乘法与协同执行 | [运行协议](native/README.md) · [脚本](native/run.sh) | [结果](../results/native/) |
| 主表、固定秩消融、原生注意力 | [M4 驱动](paper/run.sh) · [协议](paper/protocol.py) | [论文实验](../paper/README.md) |
| 跨设备执行方式选择 | [设备校准](paper/transfer.sh) | [设备对照](../paper/transfer.md) |
| 分阶段对照、Qwen 秩检验 | [共享表示](demand_space/README.md) | [双平台结果](../results/demand_space/comparison.csv) |
| 计算表示搜索 | [投影及对照](forms/README.md) | [M4](../results/forms/M4-summary.csv) · [深超](../results/forms/Linux-summary.csv) |
| KernelBench Level 2 | [逐题执行](kernelbench/README.md) · [复测](deployment/kernelbench.sh) | [逐题表](../results/kernelbench/level2.csv) |
| llama.cpp 与 Qwen3-4B | [上游部署](deployment/README.md) · [接入与实测](pipeline/README.md) | [服务请求](../results/pipeline/model.csv) |
| 4B 与 8B 分阶段测量 | [测量协议](paper/README.md) | [4B](../results/pipeline/stages.csv) · [8B](../results/pipeline/qwen8/stages.csv) |

## 深超作业

在登录节点只提交作业和查看状态。在站点授权的队列上使用 Donau。每个新作业目录放入 `benchmarks/`、`compiler/` 和站点提供的 `toolchain.sh`，后者设置 `CC`、`CXX`、库路径及 `suite`，使 `$suite/baseline-python/bin/python` 能加载 PyTorch。要求实际节点支持 SME 和 SVE2，工具链支持对应指令。

1. 从 OpenBLAS 提交 `e0166008be8e466242aa76b2ff75ce3f0fbf574a` 生成 `openblas-0.3.34.tar.gz`。本次源码包 SHA-256 为 `95e9c78b9ff086de70308ff25b4c907ed8d5e17e664ff7a054f084faf100b001`。把源码包放在构建目录，将 [build_blas.sh](demand_space/build_blas.sh) 复制为 `donau.sh`。
2. 依站点要求设置 `DONAU_QUEUE`，在该目录运行 `bash benchmarks/submit.sh`。用 `djob -ll "$(cat id)"` 跟踪作业，检查 `job.log`、`build.log` 和 `lib.sha256`。构建输出包括 ARMV9SME 的 `blas/` 与仅导出四个矩阵运算符号的 `matmul.so`。
3. 计时在构建目录下的独立子目录运行。复制所需驱动为 `donau.sh`，准备对应输入，沿用相同提交流程。提交脚本根据构建或测量任务申请资源，保存分配到的 CPU 列表。作业完成后核对日志和各批校验和。
