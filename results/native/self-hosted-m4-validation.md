# FOLDA 自托管路径验证记录

本记录只描述开发阶段的编译和正确性检查，不替代最终性能实验。测试在 Apple M4 上执行，目标为 `clang++ -O2 -std=c++17 -mcpu=apple-m4`。

SME 能力检查得到 `svl_fp32=16`。FOLDA 外积候选使用四个 ZA tile，完整块为 `32×32`。SME 生成路径使用 `__arm_new("za")` 和 `__arm_locally_streaming`，并在运行前检查流式向量长度。

## 验证项目

| 项目 | 输入 | 结果 |
|---|---|---|
| `matrix.h` 自有矩阵乘法 | `M=3,K=N=64` | 与标量参考的最大绝对误差为 `0` |
| `attention.h` 自有因果注意力 | `S=d=64` | 与标量参考的最大绝对误差为 `3.57628e-7` |
| `folda.operators` 生成的 GEMM 加因果注意力 | `M=3,K=N=64` | 生成代码运行成功，输出有限 |
| `arm_cpu` 生成的自有 SwiGLU | `M=D=R=64` | 输出有限，`sum=4.04932132e-10` |
| `arm_cpu` 生成的自有 SME SwiGLU | `M=D=R=64`，`sme64` 输入投影 | 输出有限，`sum=4.04932132e-10` |
| 矩形 SME 外积 | `m,n∈{1,7,15,16,17,31,32}`，`k=37` | 全部边界矩形通过标量参考校验 |
| 强制 NEON 矩形路径 | 同上，`engine=0` | 全部边界矩形通过标量参考校验 |

所有测试均使用 FOLDA 自有 `gemm.cpp`、`gemm_sme.cpp` 和 `self_hosted.h`。测试程序未链接 Accelerate。

## 动态依赖审计

对以上测试程序执行 `otool -L`，结果只包含

```text
/usr/lib/libc++.1.dylib
/usr/lib/libSystem.B.dylib
```

对未定义符号执行以下过滤检查没有输出。

```text
nm -u <binary> | grep -E 'Accelerate|cblas|vDSP|vvexp'
```

## 解释边界

这组验证证明 FOLDA 的主生成路径可以在不加载 Accelerate 的条件下完成编译和执行。它没有证明所有历史实验入口都已经移除外部库依赖。`arm_cpu/projection.py` 的 `pad` 选项以及 `runtime.h` 的 `FOLDA_EXTERNAL_REFERENCE` 分支仍然保留外部库对照路径。正式实验必须把自托管主路径和外部对照路径分开记录。

`self_hosted.h` 还提供了有限容量的线程局部 B 面板计划缓存。缓存键包含冻结权重指针和矩阵形状，首次调用计入准备成本，后续调用复用 FOLDA 自有面板。该机制服务于生命周期契约，不改变算子语义。`FOLDA_SELF_WORKERS` 和 `FOLDA_SELF_CACHE_ENTRIES` 默认值分别为 10 和 4，运行时还会取硬件线程数上限。正式实验应将这两个编译配置写入结果文件。

权重生命周期结束或权重地址复用前，调用方应调用 `self_clear_gemm_cache()` 清理缓存。

开发阶段的四线程探针见 `self-hosted-m4-probe.csv`。它只用于检查缓存计划的成本方向，使用 4 个 FOLDA worker 和 `VECLIB_MAXIMUM_THREADS=4` 的 Accelerate 对照，不能替代最终随机化、多轮测量协议。

## 当前开发性能探针

使用当前 `gemm.cpp`、`gemm_sme.cpp` 和 MpGEMM 的 `libmatmul_nosve.a` 在同一 C++ 进程中比较六个形状。FOLDA 在计时前持久化 B 面板，最多使用四个 worker。每个实现执行三次 warmup 和七次交错样本。

| M | FOLDA ms | MpGEMM row ms | MpGEMM dispatch ms | FOLDA 相对 row | FOLDA 相对 dispatch |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.203 | 1.670 | 1.287 | 1.388 | 1.070 |
| 4 | 1.214 | 1.664 | 1.320 | 1.371 | 1.087 |
| 16 | 1.234 | 1.684 | 1.342 | 1.365 | 1.088 |
| 128 | 2.535 | 3.537 | 3.361 | 1.395 | 1.326 |
| 512 | 9.991 | 11.761 | 12.583 | 1.177 | 1.259 |
| 2048 | 41.903 | 47.080 | 49.604 | 1.124 | 1.184 |

六个形状的几何平均速度比为 1.298 倍，相对 MpGEMM dispatch 为 1.165 倍。所有结果的最大绝对误差均为 0。该文件对应的完整协议和原始 CSV 见 `folda-current-vs-mpgemm.protocol.txt` 与 `folda-current-vs-mpgemm.csv`。这些数据是开发探针，不能替代 HPDC 2027 的完整形状体积实验。

将 B 面板打包放入每次调用的计时后，$M=1$ 的 FOLDA 约为 9.00 ms，Accelerate 约为 0.94 ms。这个结果说明模型推理必须把冻结权重的面板准备放在请求循环之外。它也验证了当前实验协议需要严格区分首次准备、稳态执行和完整请求成本。

### 扩展 tile queue 探针

为避免大形状长时间等待，采用固定 warmup 后的在线中位数窗口。FOLDA 采用同一套持久 B 面板和四 worker 共享 tile queue，MpGEMM 使用 `row_sgemm` 与 `dispatch_row_sgemm`。形状为 $M\in\{1,2,4,8,16,32,64,128,256,512,1024,2048\}$，$N=K=4096$。

| M | FOLDA ms | MpGEMM row ms | MpGEMM dispatch ms | 相对 row | 相对 dispatch |
|---:|---:|---:|---:|---:|---:|
| 1 | 1.065 | 1.874 | 1.375 | 1.759 | 1.291 |
| 2 | 0.986 | 1.665 | 1.325 | 1.689 | 1.344 |
| 4 | 0.978 | 1.660 | 1.335 | 1.698 | 1.365 |
| 8 | 0.985 | 1.671 | 1.348 | 1.696 | 1.369 |
| 16 | 0.992 | 1.721 | 1.345 | 1.735 | 1.356 |
| 32 | 1.060 | 1.711 | 1.381 | 1.614 | 1.303 |
| 64 | 1.463 | 2.337 | 2.092 | 1.597 | 1.430 |
| 128 | 2.605 | 3.617 | 3.488 | 1.389 | 1.339 |
| 256 | 5.106 | 6.212 | 6.652 | 1.217 | 1.303 |
| 512 | 10.226 | 11.442 | 12.654 | 1.119 | 1.237 |
| 1024 | 21.465 | 23.486 | 24.871 | 1.094 | 1.159 |
| 2048 | 43.086 | 46.819 | 49.797 | 1.087 | 1.156 |

该扩展探针的几何平均速度比为 1.449 倍，相对 MpGEMM dispatch 为 1.302 倍。十二个形状全部超过两个 MpGEMM 入口。原始结果见 `folda-current-vs-mpgemm-axis0.csv`，协议见 `folda-current-vs-mpgemm-axis0.protocol.txt`。

### 冻结权重 SwiGLU 探针

对 `M×4096` 输入、两次上投影、SiLU 门控和一次下投影进行完整计时。三组权重在计时前完成 FOLDA 自有面板准备，Accelerate 采用三次 `cblas_sgemm`。结果如下。

| M | FOLDA ms | Accelerate ms | Accelerate 相对 FOLDA | 最大绝对误差 |
|---:|---:|---:|---:|---:|
| 1 | 7.643 | 7.547 | 0.987 | `8.38e-9` |
| 4 | 7.799 | 16.047 | 2.058 | `0` |
| 16 | 8.463 | 14.562 | 1.721 | `0` |
| 128 | 25.703 | 33.056 | 1.286 | `0` |

该结果说明 FOLDA 的面板生命周期和融合执行能够把 GEMM 优势传递到复合算子。$M=1$ 仍接近 Accelerate，后续需要继续优化单 token 的启动和内存路径。原始结果见 `folda-current-swiglu-vs-accelerate.csv`，协议见 `folda-current-swiglu-vs-accelerate.protocol.txt`。

### 自适应三维 GEMM 体积图

在固定四线程探针之后，使用形状感知的 FOLDA 自有计划重新扫描
$15^3=3375$ 个 $(M,N,K)$ 几何点。$M$ 方向只有一个 SME 面板时使用单 worker，
多面板时使用 `min(4, ceil(M/32))` 个 worker 的私有 A 面板路径。结果和同版式
PDF 位于 `results/folda_shape_map/`。该图的比值定义为
`baseline_ms / folda_ms * 100`，高于 100 表示 FOLDA 更快。

该自适应扫描改善了固定四 worker 版本在小 $M$ 形状上的启动开销，但仍显示
FOLDA 在部分窄矩阵和超大对称形状上落后于 Accelerate 或 MpGEMM。这些回退是
当前算法状态的真实读出，不能在论文中用总体平均掩盖。完整扫描协议见
`results/folda_shape_map/protocol.txt`。数据仍属于开发阶段在线中位数，不能
替代最终多轮随机化协议。


### 统一自适应计划体积图

FOLDA 原生执行层新增 `folda_choose_schedule` 和持久 `WorkerTeam`。计划器根据
FLOP 规模与 M/N 面板数量选择 active worker 数、A 面板私有化或 B-stationary
N 面板所有权。B-stationary 路径保持完整 K 累加，避免按 K-block 反复写回输出。

最终 3375 点扫描位于 `results/folda_shape_map/folda_shape_map.csv`。在 M 面板明显多于
N 面板的中等工作量区间，计划器改用私有 A 面板的 axis=2 数据流，并对 602 个点重新计时。
当前合并结果中，FOLDA 相对 Accelerate、MpGEMM `row_sgemm` 和 `dispatch_row_sgemm`
的几何平均吞吐率分别为 0.5884、0.7689 和 0.8290 倍，超过三个对照的点数分别为
1147、1332 和 1407。模型相关子体积 N,K >= 256 的三个几何平均为 1.194、1.108 和
1.098 倍。全体积仍受 skinny GEMM 和部分超大工作集影响，因此不能把子体积优势
表述为已经超过全体积基线。该结果已生成同版式三页 PDF。
