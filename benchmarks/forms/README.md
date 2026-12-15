# 计算表示搜索

[图识别](../../compiler/folda/form_graph.py) · [候选与选择](../../compiler/folda/forms.py) · [实测驱动](bench.py) · [汇总](summarize.py)

归一化投影先计算 $H=XB$，再计算 $HC$ 与每行的平方和。冻结权重并允许浮点重结合时，可以预计算 $BC$ 和 $BB^\top$，用 $X(BC)$ 和 $x_i(BB^\top)x_i^\top$ 恢复所需结果。分母仍使用原始隐藏宽度。若其他分支需要完整的 $H$，就要保留相应计算。

| 平台 | 原图最佳 | 自动选择 | 加速比 | 同公式手写耗时 / 自动耗时 |
|---|---:|---:|---:|---:|
| [M4](../../results/forms/M4-summary.csv) | 2020.417 µs | 394.750 µs | 5.12× | [1.000×](../../results/forms/M4-batch.csv) |
| [深超](../../results/forms/Linux-summary.csv) | 626.080 µs | 97.792 µs | 6.40× | [0.979×](../../results/forms/Linux-batch.csv) |

两侧使用不同形状，各自在同一矩阵库内比较。原图与自动方案的计时不含预计算。同公式手写实现另做配对复测。强抵消输入会使重结合超出 $10^{-4}$ 误差阈值，见 [M4](../../results/forms/M4-stress.csv) 和 [深超](../../results/forms/Linux-stress.csv) 的 128 组压力测试。这是独立的补充实验。

## 复核

`python3 -B results/verify.py` 用 [M4](../../results/forms/M4-detail.csv) 和 [深超](../../results/forms/Linux-detail.csv) 的候选中位数核对主比值。逐轮记录和汇编保存在本地 `experiments/forms/`。

复测时，将本目录源码和 `compiler/folda/forms.py` 放到每批独立的空目录中。M4 用单线程 Accelerate，指定 `PYTHON`。深超用 OpenBLAS 0.3.34，按[集群说明](../README.md)提交，`toolchain.sh` 另需提供 `build_tools` 下的 OpenMP 环境。

| 目录后缀为 M4 或 Linux | 脚本 | 测量 |
|---|---|---|
| `formsM4`、`formsLinux` | `run.sh` | 原图、候选与自动选择 |
| `ctrlM4`、`ctrlLinux` | `control.sh` | TorchInductor 与同公式实现 |
| `stressM4`、`stressLinux` | `stress.sh` | 配对复测与数值反例 |

在仓库根目录运行 `python3 -B benchmarks/forms/summarize.py 新测量根目录 新输出目录 M4 Linux`。单平台复测只列对应平台。
