# 同一个图在不同 CPU 上应该执行同一个程序吗

[选择器](../compiler/folda/readout_tuning.py) · [输入协议](../benchmarks/paper/transfer_cases.py) · [测量](../benchmarks/paper/transfer.py) · [逐方案记录](data/devices.jsonl) · [设备对照](data/transfer.csv)

深超采用华为鲲鹏 920 系列计算节点。实测处理器标识 MIDR 为 `0x480fd220`，厂商码 `0x48`、部件号 `0xd22`，与 [Linux lscpu 的海思映射](https://github.com/util-linux/util-linux/blob/master/sys-utils/lscpu-arm.c#L265-L272)和[深圳超算中心 608 核资源说明](https://nsccsz.cn/service-app/resources)一致。系统报告双路，每路 304 核，每核一个线程，32 个 NUMA 域。可用指令包含 NEON、SVE、SVE2 和 SME，系统未报告 SME2。尚未核实型号后缀。本轮两机均为单线程测试，深超作业仅绑定调度器分配的一个核。

128×2048 输入、四个读者、两个独立方向时，M4 用两次矩阵向量乘法再恢复四路，耗时 54.709 µs。改用深超选择的四路整组矩阵乘法，要 82.667 µs。深超上顺序反过来，四路整组为 1109.954 µs，压缩后逐方向执行为 1153.895 µs。同一个数学下界对应不同的最优物理实现。

## 选择规则

选择器不读取处理器名称。固定一台设备、一个数学库构建和线程绑定方式，在进程内缓存执行方式。键为输入行数、输入宽度、读者数、精确秩和线程数。首次遇到某个键，交错测量整个读者组，预热 5 次再取 21 次的中位数。新图重新求独立行与恢复系数，仅复用执行方式。设备、库或绑定方式改变时应重新实例化选择器。

```python
import torch
from folda.demand import compile_demands
from folda.demand_groups import ReadoutSearch
from folda.readout_tuning import ReadoutTuner

tuner = ReadoutTuner()
with torch.inference_mode():
    graph = compile_demands(gm.eval())
    if graph is not None:
        search = ReadoutSearch(graph.folda_statistics, vector_plans=True)
        graph.folda_statistics = tuner.build(search, pilot)
```

限定为完整的单个消费者组。`direct` 以一次矩阵乘法得到全部读数，`vectors` 逐方向读出，`basis` 整组读出独立行再恢复，`split` 逐方向读出独立行再恢复。秩等于读者数时只允许前两项。主表的子集分组复杂度更高，此处单独检验物理执行方式能否复用。不能把两种候选范围的最优性混为一谈。

## 检验

两个图族分别是 $(a,b,a+b,a-b)$ 和四个独立读者，交叉四个新形状。两个设备用同一份驱动、相同的校准种子和五个未参与校准的测试种子。输入采用整数除以 64，逐图核验权重及输入散列。计时前后检查 FP32 和 FP64 输出。每个设备在一个进程中按打乱顺序执行，测试候选预热 5 次，再交错测量 25 次。测试时穷举仅用于评价，不反馈给选择器。

- 每个设备和形状先取各候选的五个测试种子中位数。8 组中 6 组选择不同。16 项里 15 项选中实测最快的候选。唯一的误选是 M4 满秩 64×1024，逐方向执行为 35.208 µs，整组为 32.792 µs。
- 对每个设备计算“另一台的方案在本机的时间 ÷ 本机选择的时间”，16 项几何平均为 1.146×。更强的共同固定对照允许每组图事后选一个使两机耗时乘积最小的方案。相对它，本机选择的几何平均加速为 1.027×。即使每次都能选中两机各自的最快候选，相对这个对照也只有 1.032×。本轮数据不支持将设备选择单独作为主要贡献。
- 8 组首次校准耗时中位数在 M4 和深超分别为 3.91 ms、70.37 ms。复用时仍须给新权重做精确分析，连同投影准备分别为 27.45 ms、149.76 ms。需要同一冻结图重复执行才能摊销这些开销。
- 没有针对特定处理器编写选择分支。测量发现只能说明整套软件和硬件环境改变时，执行方式可能改变。尚未隔离处理器微架构、数学库、框架版本的各自作用。

## 复现

使用独立工作目录，放入 `compiler/`、`benchmarks/`。M4 运行 `PYTHON=/path/to/python bash benchmarks/paper/transfer.sh`。深超使用已核验的 [OpenBLAS 0.3.34 构建](../benchmarks/demand_space/README.md)，把工作目录放在含 `lib.sha256`、`matmul.so` 和 `blas/` 的构建目录内。准备站点 `toolchain.sh`，将 `transfer.sh` 复制成 `donau.sh`，按[作业提交规范](../benchmarks/README.md)执行 `bash benchmarks/submit.sh`。先核验四个矩阵计算符号均绑定到指定库，缺少任何一项都会中止。保留 `transfer/`、`transfer.sha256`、作业日志及绑定记录。正式跨设备表只采用 0.3.34。
