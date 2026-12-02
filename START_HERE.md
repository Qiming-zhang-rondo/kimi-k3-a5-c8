# 当前：NoPack格式门禁已修；复用已编译P库

执行 [FORMAT_GATE_FIX_TASK](framework_integration/FORMAT_GATE_FIX_TASK.md)。直接原因是Python精确类型判断误拒绝Torch-NPU 2.10的`Format(IntEnum)`。本轮同时修Python/C++ plain格式策略，保留stride/对齐/storage检查，并补上首例失败也能落盘的原始格式诊断。

无需再编译ASC或升级CANN：复用已编译的P NoPack库，更新源码后仅自动重编薄C++ bridge。用本次原版runner，撤销现场临时`.contiguous()`改动，沿用已有独立数学/Graph门禁即可。全部P融合仍在同一份源码里；不自动重启服务。

当前D TPOT15.6ms对纯C4 14.95ms作为有效基线保留。实际NoPack是否选中用完整kernel名及选路元数据确认，不能从延迟或已设置开关推断。
