# FOLDA 评测平台

[KernelBench 算子协议](../kernelbench/README.md) · [实机结果与边界](../../data/README.md)

研究问题分成两项。KernelBench 检验编译器能生成多少正确且更快的完整前向程序。llama.cpp 检验这些变换在语言模型的请求路径上有多少潜在价值。两项用不同的分母、计时边界和对照。本目录记录未经改写的上游基线。[后续接入实验](../pipeline/README.md)另行对照 FOLDA 的三种执行方案。

## 一、KernelBench

固定 [KernelBench 423217d](https://github.com/ScalingIntelligence/KernelBench/tree/423217d9fda91e0c2d67e4a43bf62f96f6d104f1)。[全量目录](../kernelbench/catalog.json)的文件哈希覆盖四个级别。执行范围为 Level 2 全部 100 题，原题尺寸、CPU、推理模式。该适配不参加 GPU 排行榜。

- 使用 [run.sh](../kernelbench/run.sh) 原协议。矩阵题三个种子 127、331、659。卷积回退两个种子 127、331。每个进程单独创建模型。
- 用原图和改写图的完整前向比较。矩阵题前 3 轮预热，后 5 轮取中位数，再跨进程取中位数。相对原单精度和双精度参考的最大绝对误差均须严格小于 $10^{-4}$。失败不计入加速。直接调用矩阵库的区域归于部分生成。
- 主表与独立的全原生 SME 对照分开。框架回退只能说明原图能够执行且输出有限、可重复。`validated_ratio` 仅在合格案例填写。原始计时包含超差案例供归因。

新运行传入尚未创建的输出目录、外部固定版本和 FOLDA 根路径。单独保存同份源码、原始记录和汇编。可直接使用原有汇总入口。

```sh
bash experiments/deployment/kernelbench.sh /path/to/KernelBench "$PWD" /path/to/new-output
python3 -B experiments/kernelbench/summarize.py /path/to/new-output
```

## 二、llama.cpp 与 Qwen3-4B

部署侧使用 [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B/tree/1cfa9a7208912126459214e8b04321603b3df60c) 和 [llama.cpp 0da2b84](https://github.com/ggml-org/llama.cpp/tree/0da2b846c5ab3a009f8ee022e065c95a3c4f4ac4)。模型有 36 层，每层包含 32 个查询头与 8 个键值头，每头 128 维。原检查点为 BF16。使用原版转换器将权重展开为 FP32。`weights.py` 检查全部权重的名称、形状和每个元素的二进制值。此举保持发布的权重精度，无法恢复模型发布前舍弃的精度。

- [build.sh](build.sh) 从固定源代码归档构建 CPU、Apple Accelerate 和 BLAS 后端，关闭 Metal 与 OpenMP。保留编译命令、链接关系和二进制哈希。源代码压缩包没有 Git 元数据，因此程序自行显示的版本可能为 unknown。
- [bench.sh](bench.sh) 调用官方 llama-bench。输入处理测试 pp 处理完整前缀。生成测试 tg 先准备指定深度的键值缓存，再计时 16 次逐词计算，预填充和恢复缓存不计入 tg。两者使用上游合成词元。每种线程和阶段在两个独立进程各测三次，两轮交换线程顺序。每进程先取单位词元耗时中位数，再取两个进程中位数，最后换算每秒词元数。进程级内存及计数器包含加载、预热等开销，不按算子解释。
- [serve.py](serve.py) 启动同一版本 llama-server，仅监听回环地址的临时端口，单槽、串行，退出时终止该实例。使用 WikiText-2 原始测试集的互不重叠片段，词元由 Qwen 分词器生成。客户端直接提交词元编号，首词时间从发送 HTTP 请求前到收到第一个带词元的流式事件，含回环通信，不含分词、模型启动和排队并发。关闭提示缓存，温度 0，固定请求生成 16 词元。每个输入长度预热一次，保留后续八次，报告中位数和最大值。后续每词时间为最终事件与首词事件时间差除以 15，含收尾开销。启动就绪时间单列。这里测的是原始补全文本，不套聊天模板。
- [profile.cpp](profile.cpp) 用 llama.cpp 的 C 接口对同一输入做普通和带回调的配对执行。依次处理完整前缀和固定的八个后续真实词元，避免两次生成不同文本。每种长度预热一轮，再交错测三轮。每次比较全部词表分数。回调在每层 `ffn_inp`、`l_out` 与输出 `result_output` 处分段。前段含归一化、QKV、位置编码、缓存读写、注意力、输出投影和残差。后段含归一化、门控前馈和残差。首层前段还含图启动。输出头还含末层归一化。最后一层可只计算最后一行前馈。回调会切分执行图并引入同步，计时扰动单列。只有未插桩数据用于描述正常端到端速度。
- [upstream.py](upstream.py) 将已逐元素验证的 FP32 权重以文件映射方式绑定到 Hugging Face 官方 Qwen3ForCausalLM，实现与原图相同的共享输出头，使用 eager 注意力和缓存。另以 [reference.py](reference.py) 重新实现因果注意力、查询和键的逐头归一化、旋转位置编码及前馈网络，整段重算，分别用 FP32 与 FP64，避免通用模块内部强制回到 FP32。每个长度仅在输入结束及第 8 个后续词元后对照完整词表分数。对照是原始分数，不使用采样结果替代数值正确性。
- 对候选算法的验收至少包括两份参考各自的最大绝对误差均小于 $10^{-4}$，并记录与未修改 llama.cpp 的直接差异。若两份参考差距已经达到 $2\times10^{-4}$，按三角不等式不存在同时过线的结果。现有基线自身超差也照实列出。任何不合格的输出都不纳入合格加速比。
- 正式控制量包括权重与键值缓存均为 FP32，Flash Attention 关闭，GPU 卸载为零，逻辑与物理批大小均为 512。对照时固定模型、线程数、批大小、缓存设置、输入编号和分词器，单列编译、持久表准备和载入成本。部署测试不与 KernelBench 速度求平均。

## 三、复现

在 M4 上从 FOLDA 仓库根目录打开 Bash。需要 CMake、Ninja、Apple Clang、curl 和足够空间同时存放约 8 GB 原分片与 16 GB 推理权重。使用已安装 PyTorch 2.8.0、Transformers 4.57.6、tokenizers 0.22.2、safetensors 0.7.0、pyarrow、NumPy、PyYAML、protobuf、sentencepiece、tqdm 的 Python 环境。gguf-py 使用 llama.cpp 源码附带版本。

以下命令新建运行目录，从固定提交获取公开文件清单。`qwen.py` 对照清单校验每个下载文件。`requests_wiki.py` 使用相同模型的分词器和固定版本的 WikiText-2，随机种子为 7619。2,048 词元的备用输入不计入统计。

```bash
set -euo pipefail
FOLDA="$PWD"
export PYTHON="$(command -v python3)"
mkdir -p output
work="$(mktemp -d "$FOLDA/output/qwen3.XXXXXX")"
cp "$FOLDA"/experiments/deployment/*.{sh,py,cpp} "$work/"
cd "$work"
curl -fLsS https://codeload.github.com/ggml-org/llama.cpp/tar.gz/0da2b846c5ab3a009f8ee022e065c95a3c4f4ac4 -o llama-src.tgz
bash build.sh
curl -fLsS 'https://huggingface.co/api/models/Qwen/Qwen3-4B/revision/1cfa9a7208912126459214e8b04321603b3df60c?blobs=true' -o qwen-4B.json
"$PYTHON" -B qwen.py qwen-4B.json qwen huggingface.co
mkdir -p output/qwen-config
cp qwen/tokenizer.json output/qwen-config/
"$PYTHON" -B requests_wiki.py
cp experiments/deployment/inputs/{*.ids,requests.json} .
bash run.sh
"$PYTHON" -B summarize.py .
```

如需节约部署机器的磁盘空间，先在完成验证的运行目录用同一 Python 环境运行 `python -B restore.py --headers`。该脚本保存原分片文件头，用已逐元素核对的 FP32 文件重建 BF16 字节流并核对每份原始哈希，不写出大文件。保留推理文件、权重清单、文件头和原配置，日后 `python -B restore.py --write` 可恢复缺失的原始分片。此工具仅适用于本轮经验证可逆的权重转换。

公开快照的复算入口为 `python3 -B data/verify.py`。持有原始归档时还可在 FOLDA 根目录运行以下命令。前三项依赖本地实验文件，最后一项为轻量协议测试。若需校验上游 270 个任务的内容，可在第一条命令末尾加上固定提交的 KernelBench 源码压缩包路径。

```sh
python -B experiments/deployment/operators.py experiments/deployment
python -B experiments/deployment/audit.py experiments/deployment
python -B experiments/deployment/summarize.py experiments/deployment/formal
python -B -m unittest discover -s experiments/deployment -p 'test_*.py'
```


原始快照包含 `rerun/level2/` 和 `formal/`。重算逐题统计使用仓库中的汇总程序。若额外核验原始源码包，优先读取实验的 `rerun/folda-stage/`。已清理该副本时，核验程序从本地 Git 提交 `69e97cf` 读取原始源码，需保留相应历史。用 `python -B experiments/deployment/export.py experiments/deployment output/baseline` 导出到新目录，`kernelbench/` 与 `qwen/` 分别存放两套结果。
