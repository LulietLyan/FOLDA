# 论文补充实验与复算

下列命令在仓库根目录运行，测量时请使用独立的新目录。保留完整的 `compiler/`、`benchmarks/` 和 `results/`。旧数据与本轮分开保存。公开复算不需要框架、权重或私有日志。

## 公开复算

```sh
python -B results/verify.py
```

在具备 PyTorch 的环境运行五个测试集。主实验、迁移与既有原始归档的复算见[论文数据](../../paper/README.md)及[迁移记录](../../paper/transfer.md)。

```sh
for suite in compiler benchmarks/demand_space benchmarks/deployment benchmarks/paper benchmarks/pipeline; do
    python -B -m unittest discover -s "$suite" -p 'test_*.py' || exit
done
```

## Level 2 原题和派生图

固定 [KernelBench 423217d](https://github.com/ScalingIntelligence/KernelBench/tree/423217d9fda91e0c2d67e4a43bf62f96f6d104f1)。将其 `KernelBench/level2` 目录放到测量根目录的 `level2/`。程序按本库 `catalog.json` 核对每个源文件后才导入。审计在 M4 和本地 CPU 得到相同的 100 行，按文件内容比对。它只执行图追踪与编译。旧版完整前向见[上游对照](../deployment/README.md)。

```sh
export PYTHON=/absolute/path/to/python
"$PYTHON" -B benchmarks/kernelbench/demands.py level2 demands.csv
bash benchmarks/kernelbench/derived.sh
mkdir proof
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
for seed in 127 331 659; do
    "$PYTHON" -B benchmarks/kernelbench/proof_order.py "$seed"
done
```

种子加题号的 1000 倍。D18、D51 在原首次归约的输入增加三个掩码分支，沿用下游子图并检查第一个输出与原题一致。自动选择比较四种实现，另一次强制单组，独立检验先对掩码消元的影响。后者逐种子核对输入散列。公开文件在 [results/kernelbench](../../results/kernelbench/)，含预热和逐次时间、各方法误差及失败任务，空白加速比表示未通过。D18 的 FP32 与 FP64 差距可从 `derived.jsonl` 的 `pre.torch[1]` 复算。

## 共享表示、成本与配对干预

M4 使用 macOS 26.4、Clang 21、Python 3.9.6、PyTorch 2.8.0 和 Accelerate。单线程算子由系统调度，不锁频。深超 Linux 使用 Donau 分配、Clang 23、Python 3.11.14、PyTorch 2.7.1+cpu、OpenBLAS 0.3.34。CPU 为鲲鹏 920 系列，报告 SME，未报告 SME2。内存复制探针以 128 MiB 读及 128 MiB 写除以去掉首次后的七次耗时中位数估计吞吐。

在两台机器上各测 `standalone` 和 `projection` 两批，每次使用新目录。前者是七个受控图的单独部署，后者将 Wide 的四个掩码改为线性独立的四个掩码，再只改最后两行权重。两种方法分别编译和校准。每个种子单独进程，图和策略顺序随机化。使用 [protocol.py](protocol.py) 的五个种子，组校准预热 3 次计 11 次，完整前向预热 5 次计 25 次。按种子先取中位数，再取五个中位数的中位数。分组方案完全相同时复用一份计时。两平台散列覆盖校准输入、测试输入和按名称排序的全部参数及掩码。权重干预另核对不含最后两行的共同部分。

```sh
# macOS, set PYTHON to the PyTorch interpreter
STUDY=standalone bash benchmarks/paper/transfer.sh
# In a second clean copy
STUDY=projection bash benchmarks/paper/transfer.sh
```

深超按[集群说明](../README.md)和 [build_blas.sh](../demand_space/build_blas.sh) 准备父目录中的 `blas/`、`matmul.so` 和 `lib.sha256`。站点的 `toolchain.sh` 设置 CC、CXX、LD_LIBRARY_PATH 和含 baseline-python 的 suite。登录节点只提交作业和管理文件。每批作业从同一 NUMA 节点分配的两个核中选一个绑定，用动态加载器核对 PyTorch 的 sgemm、sgemv、dgemm 和 dgemv 均绑定到指定归档生成的包装库。

```sh
# Inside a fresh child directory for each study, with DONAU_QUEUE set
printf '%s\n' '#!/usr/bin/env bash' 'STUDY=standalone bash benchmarks/paper/transfer.sh' > donau.sh
bash benchmarks/submit.sh
# Use STUDY=projection in the second job
```

[公开记录](../../paper/data/)的 `standalone.jsonl` 和 `projection.jsonl` 以 ns 保存分段与整段计时。`costs.csv` 中 total 是从 FX 追踪到安装的独立总计时。分段依次覆盖追踪、分析、权重合并、改图、子集索引、Independent 初始化或 FOLDA 消元、构造候选、校准、动态规划和安装。阶段中位数不要求相加等于总计时中位数。存储统计分别记录输入转换、输出和常驻缓冲区字节，不等同于进程峰值。原主表的 calibration_ns 已含 pilot_ns 和 solve_ns。切勿相加。`first_le` 与 `last_le` 给出累计成本不高于 Independent 的正整数调用区间。前者为空表示从未回本，只有后者为空表示无上界。部署成本不含参考输出生成、验收或解释器启动。

## Qwen3 与 llama.cpp

先按[部署](../deployment/README.md)生成 4B 的 WikiText-2 输入和参考，再按[集成](../pipeline/README.md)设置 FOLDA_PLAN 为本库 `results/pipeline/frozen.json` 的绝对路径并完成构建。以下 BASE 为包含原版 build 和 integration/build 的实验目录，FORMAL 为 4B 基线目录。服务路径名 joint 指分块流水。两个长度各有独立进程，固定顺序在 512 时翻转。每条路径先热身一次，再测四个相同提示。HTTP 每次生成 16 个词元，种子 7619。另用 C 接口对每个长度预热一次，测两轮固定的八步 Decode。两类记录互不相加。

```sh
python -B benchmarks/pipeline/stages.py "$BASE" "$NEW/stages"
python -B benchmarks/pipeline/stage_report.py "$NEW/stages" "$FORMAL"
```

8B 的宿主侧准备复用部署依赖，参考环境为 PyTorch 2.8.0、Transformers 4.57.6 和 NumPy 2.2.6。D 指新建的本地目录。保留 BF16 原片和 FP32 GGUF 约需 50 GB。使用与 4B 相同的 llama.cpp 归档和分词器，固定版本及散列见 [qwen8.json](../../results/demand_space/qwen8.json)。下载器对 ModelScope 文件逐个验证大小与 SHA-256，版本变更时停止。GGUF 比对所有 399 个张量的位模式，随后可只传输原分片与头部和偏移表。参考得分文件含前缀结束及八个固定词元后的两个完整词表。模型检查必须使用完整权重。

```sh
mkdir -p "$D/llama-src"
tar -xzf "$FORMAL/llama-src.tgz" --strip-components=1 -C "$D/llama-src"
cp "$FORMAL/128.ids" "$FORMAL/512.ids" "$FORMAL/requests.json" "$D/"
python -B benchmarks/deployment/scale.py fetch "$D"
python -B "$D/llama-src/convert_hf_to_gguf.py" "$D/8b" --outtype f32 --outfile "$D/8b-f32.gguf"
python -B benchmarks/deployment/scale.py map "$D"
python -B benchmarks/deployment/scale.py refs "$D"
python -B benchmarks/demand_space/qwen8.py "$D/8b" "$FORMAL" "$D/scale8"
```

最后一条重做模素数满秩证明及首层输入。公开记录只提供维度和证明摘要，轻量复算不重建逆矩阵。将 scale8 下的 inputs 和 inputs.sha256 复制到 M4 的独立运行目录，在其中执行 `SUITES=gqa bash benchmarks/paper/run.sh`。保存的 8B 组输出与 FP32 参考使用相同公式。该局部测量使用 SME/SME2 和 Accelerate。整模型服务使用另一套实现。

深超在与独立部署相同的 BLAS 父目录下另建工作目录，放置完整代码和 toolchain.sh。将两个 ids 文件和 requests.json 放在工作目录。将 llama-src.tgz、五个 safetensors、prefix.bin 和 layout.json 放在 capacity/ 下。等待传完后再创建 delivered 标志。复跑用全新路径，避免网络文件系统继续命中刚刚改名的目录。本轮还原作业申请 16 GB，文件映射可使常驻集超过该值，复现命令为还原阶段预留 32 GB。以下各段须等上一作业成功且日志末尾出现 done 再提交。本轮成功的服务作业引用同一构建与输入，但在另一个全新子目录提交。两批早期作业在进入推理前因计算节点缺少外部 time 或目录已存在而退出，最终脚本直接调用驱动。两个服务作业各申请单 NUMA 节点上的 4 核和 64 GB。实际分别分配在两台 565 GiB、无交换空间的节点，均由 taskset 绑定核 0 至 3，启动时可用内存分别约 469 和 432 GiB。日志分别放在 128/ 和 512/。构建用 CMake Release，关闭原生架构推断与 OpenMP，指定 armv8.2-a+dotprod+fp16。两版均核对 ggml-blas 的 cblas_sgemm 动态绑定，集成版将自定义算子使用的单线程 BLAS 私有化。另见 [linux.sh](../pipeline/linux.sh) 和 [linux_prepare.sh](../pipeline/linux_prepare.sh)。

```sh
chmod 700 benchmarks/pipeline/linux{,_prepare}.sh
dsub -s "$PWD/benchmarks/pipeline/linux.sh" -q "$DONAU_QUEUE" -R 'cpu=12,mem=24GB' -nn 1 -N 1 -n folda-build -T 3600 --cwd "$PWD" -o "$PWD/linux.log"
# After the build and transfer
touch capacity/delivered
dsub -s "$PWD/benchmarks/pipeline/linux_prepare.sh" -q "$DONAU_QUEUE" -R 'cpu=4,mem=32GB' -nn 1 -N 1 -n folda-restore -T 1800 --cwd "$PWD" -o "$PWD/restore.log"
# After digest verification
bash benchmarks/pipeline/arm_submit.sh
```

## 从私有原始记录重导出

以下操作会重写论文数字文件，只在复算副本中执行。R 下的 m4/ 含 derived、proof、standalone、projection，arm/ 含 standalone、projection，local8/raw/ 含单组重放。将 4B 的六个目录放在 stages/，8B 放在 arm-stages/128/ 和 arm-stages/512/。保持 server/、profile/ 和请求清单，不需要复制可执行文件。归档目录 `experiments/review` 由 Git 忽略。基准输出和导出文件应在保留原件的前提下对照。

```sh
python -B benchmarks/paper/supplement.py "$R"
python -B benchmarks/pipeline/stage_report.py "$R/stages" "$FORMAL"
python -B benchmarks/pipeline/stage_report.py --8b "$R/arm-stages" "$D"
python -B results/verify.py
```

stage-profile.csv 由 stage-prefill.csv 和 stage-decode.csv 复算。attn 从上一层输出计至本层前馈输入，包含注意力之外的投影、旋转位置编码和残差等。ffn 从前馈输入计至本层输出，head 包含末层归一化。比例分别取回调计时占该次带回调总时间的中位数，overhead 是逐次配对的带回调与无回调时间比减一的中位数。首层计入启动。正文端到端和纯解码时间均不含回调。

原始请求散列采用无空白的十进制 ID 数组 JSON。单独记录服务器预填充、客户端首词及末事件、进程就绪、进程峰值常驻内存、同步 Decode 时间和检查点误差。所有运行保留失败，只有输出词元一致且相对原版、FP32 和 FP64 的检查点最大绝对误差均严格小于 1e-4 才显示合格加速比。数值验证只覆盖指定位置。stages.csv 的 gain 是完整请求中位数之比，wins 和 paired_geomean 按相同提示逐一配对，仅对合格结果统计。
