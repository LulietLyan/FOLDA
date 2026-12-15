# 首次消费时协作完成生产者

[调度入口](../../compiler/folda/row_graph.py) · [协作队列](../../compiler/folda/row_queue.h) · [原生执行](portable.cpp) · [实验驱动](portable.py) · [复算](portable_summary.py)

以 24 行、4 列的矩阵为例，每行归一化互相独立。按 8 行分成三个工作单元。假设后台线程已做完第 1 至 8 行，正在算第 9 至 16 行。矩阵线程第一次需要这个结果时，若只等待，最后 8 行仍要由后台线程算。协作模式允许矩阵线程领走第 17 至 24 行，然后双方都完成才能开始矩阵乘法。任务粒度、计划地址和归约顺序不变。计数器记录已完成行数，不能把“已领取”当作“已完成”。

目前仅接受可信的行任务表。后台线程按提交先后领取，矩阵线程只帮助当前等待的生产者，不越过依赖提前改写后续缓冲区。两个描述符在等待返回前不能复用。注意力用 `direct=True`，消费行主序概率，不再分配转置临时区；该计划不能交给原来的 SME 转置后端。没有改变原后端的默认行为。协作等待是运行时策略，不是一般计算图自动变换，也不能据此主张原创性。

## 冻结协议

Frozen exploratory screen, 2026-12-14. No change to default lowering. Compare complete
FP32 forwards, excluding input creation, planning, one persistent worker and allocation.
Use 3 warm-ups, 12 timed shuffled rounds, 5 independently seeded processes. Report
median of process medians, paired wins and every shape in portable.py. Seed 0 is a
separate tail/window smoke test. One shared work arena and output per shape. No
precomputed projections or softmax. Check pre/post snapshots, finite outputs, NaN
guards and maximum absolute error strictly below 1e-4 against explicit FP64.

The primary pair is assist vs pair: identical calls, addresses, wait positions and
8-row work units. At a join, the caller may claim unstarted rows of that producer
only; already claimed rows must still finish. The worker prefers the oldest pending
producer. Count claimed rows, not inferred wait time. Require bitwise equality.
Projection uses 64-row tiles with three readers; attention uses 128-row tiles and a
row-major consumer with no explicit transpose. Alternative fixed tiles: 128 and 48.
Both use one BLAS thread plus one worker. Library controls use a single merged
projection or serial 128-row attention, with BLAS set to one (serial) or up to two
threads (library). Thread configuration changes outside timing. Apple controls allow
Accelerate to choose under VECLIB_MAXIMUM_THREADS=2; not a measured worker count.

Secondary: keep the pressure schedule (advance every fourth score starting at 2)
and compare low/recent/ring with equal-capacity slots, the same arena and identical
calls. Require bitwise equality to pair. Three slots are deliberately induced.
No comparisons of absolute latency with SME or between systems. No cache claim.
On Apple flag a batch if a sampled other process reaches 100%. On Donau request
two cores in one NUMA domain and restrict affinity to scheduler allocation. Preserve
failed runs and flag interference rather than deleting individual points.

Follow-up after seeing the first M4 batch: on the same shapes and seeds, replace
scalar softmax with vDSP and vForce, using a per-thread scratch vector grown on
demand. Keep the RMS path unchanged. Add barrier: start with the same two-slot
plan and addresses but move each join directly after submission, with caller
participation still enabled. This probes whether inter-tile overlap beats simple
parallel mapping. Require bitwise equality to pair within the batch. This diagnostic
is not a new holdout. Compare within each run, not timings from different runs.

Independent M4 validation frozen after both screens: use HOLDOUT and HOLDOUT_SEEDS
with the same vDSP build, constants, methods and error criteria. Keep all six cases
in the primary assist vs pair geometric mean, including one single-tile case per
family. The single-tile assist and barrier schedules coincide and cannot demonstrate
overlap. For the four multi-tile cases separately compare assist vs barrier. Do not
generate pressure variants when there are fewer than three tiles. Compare against
both fixed tiles and the up-to-two-thread library even when the library wins.

## 独立的前缀等待实验

在新形状计时前冻结。只研究一种依赖变换：将“整块完成”替换为“读者所需的行已经完成”。两个图共用 `wave.row_frontier`。仅允许逐行独立的生产者和写入互不重叠输出的读者。将每个读区间按 32 行分段，按右端点稳定排序；在需要更长的连续前缀时才发出等待。末尾补齐到整块以释放描述符。没有提前回收地址、重选生产块或改写算式。按生产者的完整生命期保留原工作区。

使用 `portable_mac.sh "$py" frontier`，M4 vDSP、原线程预算、8 行领取单元、原 64/128 行生产块、`FRONTIER` 六形状及 `FRONTIER_SEEDS` 五种子。主比较为 prefix 相对 split：相同切分与协作策略，仅改变等待；实际采用门槛是相对未切分 assist 也有收益。prefix_wait 对 split_wait 禁止主线程协作，单独检验该机制。保留 pair、alternate、serial 和 library。所有新方法均按位核对 pair，仍须满足原 FP64 等检查。预热、交错、负载阈值和统计沿用初筛。每类都包含一个仅有单个生产块的案例。禁止事后逐形状选择最佳条带宽度。

## 后续验证：在消费点确定边界

固定切分实测后另用 `PULL` 六个形状和 `PULL_SEEDS` 五个种子。只改变同一条前缀规则的边界确定时机。对每个尚未消费的后缀，观察连续完成的行数。如果已全部就绪，或还没有完整的 32 行可读，则保留整个后缀为一次消费；否则取当前已就绪的最长 32 行整数倍前缀，立即消费后重复。无估时模型或按算子选择的参数。每次实际切分计数，零次切分的调用不能声称获得了重叠收益。

M4 `portable_mac.sh "$py" pull`。主比较 pull 对 assist，控制组 pull_wait 对 pair（均不协作）；保留 split、prefix、alternate、serial、library。仍要求所有切分输出对 pair 逐位一致。其余精度、线程、预热、统计和负载规则不变，包含全部六形状，不与上一批绝对耗时交叉比较。

## 复现

前缀实验使用下列同一份文件清单，在两个新目录中分别执行 `bash benchmarks/wave/portable_mac.sh "$py" frontier` 和 `bash benchmarks/wave/portable_mac.sh "$py" pull`。精确复现历史版本用相应批次的源码快照重新构建，不要混用不同版本的动态库。复算时将两个批次目录传给 `portable_summary.py`。本地可另用 `clang++ -std=c++17 -pthread -O2 -Icompiler benchmarks/wave/test_row_queue.cpp -o output/test_row_queue` 构建并执行队列测试。

队列只支持一个后台线程和一个同步调用者。行按递增顺序领取。调用者检查前缀时自己没有执行中的行，故连续完成边界为“下一待领取行”与“后台正在处理的首行”的较小值；若后台空闲，后者取总行数。读边界和更新进度使用同一互斥锁，只有等待抵达末行才允许复用任务描述符。此性质不适用于多后台线程或跨行归约。

本地在 FOLDA 仓库根目录执行。只打包下列文件；不传旧二进制、私钥、环境或历史数据。固定包解压后每批使用空目录，不能把整份仓库用作运行目录。复算需要 Python 和 PyTorch。

```bash
tar -czf wave.tgz compiler/test_wave.py \
    compiler/folda/{intervals.py,placement.py,lifetime.py,row_graph.py,wave.py,row_queue.h} \
    benchmarks/wave/{portable.cpp,portable.py,portable.md,portable_mac.sh,donau.sh}
python -B benchmarks/wave/portable_summary.py experiments/wave/portable-holdout
```

M4：在远端新目录解包，执行 `bash benchmarks/wave/portable_mac.sh "$py" holdout`。其中 `py` 为核对过的 PyTorch Python 路径。省略末尾参数为标量初筛，`vdsp` 为原形状的追加消融，`holdout` 为新形状与新种子。需 macOS 15 以上的 Accelerate 线程模式接口。系统选择线程与核心，不声称固定绑核。

深超：从干净源码构建。在本地用下式导出，尤其不能让 Windows 的 Git 自动把脚本换行改为 CRLF。

```bash
git -c core.autocrlf=false -C ../references/repos/OpenBLAS archive --format=tar.gz \
    e0166008be8e466242aa76b2ff75ce3f0fbf574a > openblas-0.3.34.tar.gz
```

以上为 Bash 命令。Windows PowerShell 5 使用 Git 的 `-o` 参数指向绝对路径，不用 `>` 传输二进制。将源码压缩包、`donau.sh`、`submit.sh` 和已核对的站点环境脚本 `toolchain.sh` 放进新目录。该环境脚本设置 `CC`、`CXX`、运行库路径和 `suite`，其下 `baseline-python/bin/python` 应能导入 PyTorch。使用支持 SME 的 Clang，且必须提交到有 SME 及 SVE2 的实际计算节点。

提交脚本默认使用站点的默认队列。如需指定队列，在提交终端设置 `export DONAU_QUEUE=你的作业队列名`。

1. 在登录节点运行 `bash submit.sh`。它仅提交作业、等待分配并保存 CPU 列表。用 `djob -ll "$(cat id)"` 检查状态，核对 `job.log`、`build.log` 和库校验和。
2. 构建成功后在该目录下新建子目录，解开 `wave.tgz`，复制上述三个脚本到子目录根，不要复制 OpenBLAS 压缩包。再次执行 `bash submit.sh`。申请同一内存域的两个核，不指定节点，启动前按分配绑定。最初实测超时上限为 900 秒，复现脚本预留 1800 秒。
3. 取回 `compiler/`、`benchmarks/`、`donau.sh`、`raw/`、`all.sha256`、`portable.s`、`portable.so`、`job.log`、`id`、`cpus` 至同一批次目录。复算器会先检查源码和数据校验和。不要用迁移前的静态库替代新构建。
