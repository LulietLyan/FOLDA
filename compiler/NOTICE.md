# 第三方代码归属

以下模块部分源自 [triton-lang/triton-cpu 8261cd0](https://github.com/triton-lang/triton-cpu/tree/8261cd0638ca4745bb14133ca586e3bce19654ef)。[原文件校验值](upstream.sha256)与[许可证](LICENSE.triton)保存在本目录。只迁入需要的源代码。上游变更按模块评估和测试。

| 上游文件 | 当前代码 | 已完成的重构 |
|---|---|---|
| [后端基类](https://github.com/triton-lang/triton-cpu/blob/8261cd0638ca4745bb14133ca586e3bce19654ef/python/triton/backends/compiler.py) | [backend.py](arm_cpu/backend.py) | 目标改为 CPU 架构和操作系统，移除 GPU 线程束及设备运行时接口 |
| [CPU 后端](https://github.com/triton-lang/triton-cpu/blob/8261cd0638ca4745bb14133ca586e3bce19654ef/third_party/cpu/backend/compiler.py) | [CPUBackend](arm_cpu/backend.py) | 保留选项解析、哈希和编译阶段注册机制，改为显式设置投影及库调用策略 |
| [编译驱动](https://github.com/triton-lang/triton-cpu/blob/8261cd0638ca4745bb14133ca586e3bce19654ef/python/triton/compiler/compiler.py) | [driver.py](arm_cpu/driver.py) | 将按序执行编译阶段的逻辑抽离为独立离线驱动，移除即时编译缓存、GPU 启动和上游全局状态 |
