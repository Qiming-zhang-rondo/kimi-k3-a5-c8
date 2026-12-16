## 核对实际 worker 的 hot128 head 数

执行 [head 和内核命中检查](framework_integration/HOT128_HEAD_CHECK.md)。上次 `--heads 8` 是测试参数，从已运行 worker 读取真实 `local_heads` 和选路后再判断。原统一接入流程如下。

# GLM hot128 在 VA 上统一接入

执行 [P/D 共用库的完整步骤](framework_integration/UNIFIED_HOT128_VA.md)。P、D 均用 `--arm candidate` 与同一个 `--expect-library-sha256`。使用 VA 构建的 `libqsfa_recent128_direct.so`。T≤8 的适用形状走 `_nopack_b_reader`，大 T 走同库原生 S1。一次完成扩展 batch Graph 门禁、实际 worker 库核对、每个 rank 的运行 trace 和真实 PD 请求。

现场 Mooncake 配置仍按 [对应修复步骤](framework_integration/MOONCAKE_PROTOCOL_FIX.md) 核对。以下是较早的范围与执行记录，其中实验时固定 P 对照臂的安排已由统一接入步骤替代。


---

# 当前优先：落实metadata修正，单进程通过后才启动整套

最新eaecd7e已经通过protocol校验，但实际metadata_server仍为空。执行[逐步修正任务](framework_integration/MOONCAKE_PROTOCOL_FIX.md)：用[配置检查/副本生成工具](framework_integration/mooncake_config_guard.py)生成新副本，显式切换实际容器内启动脚本的MOONCAKE_CONFIG_PATH，要求CONFIG_READY及ACTUAL_BACKEND_CONFIG_OK，再做单进程Store客户端门禁。失败即停，不要反复启动8个模型worker。

不得删配置、删Store、猜Redis/端口/升级包或重启其他人的服务。完整原始日志留内网；若仍失败，按任务表定位第一条内部ERROR，内网agent自行处理普通API/工具问题，再一次性回传脱敏结果。9项宿主配置检查和4个Bash代码块语法检查通过；实际设备、Store、PD尚待内网验证。

---

# GLM Recent-128 · MXLLM 隔离接入及服务实测

内网 Agent 从 [AGENTS.md](AGENTS.md) 与 [VA_TODAY.md 续跑步骤](VA_TODAY.md#resume) 开始。上一轮 64c26d7 已校验双库。请用新脚本处理旧包冲突，完成实际 MXLLM 接入，确认每个 D rank 的小 T 新内核命中和 A/B 精度，再测 TTFT、TPOT。只在已授权的隔离测试资源执行。

---

以下保留早期实验记录，旧任务指令不适用于本轮。

## 历史 NoPack 格式修复

执行 [FORMAT_GATE_FIX_TASK](framework_integration/FORMAT_GATE_FIX_TASK.md)。直接原因是Python精确类型判断误拒绝Torch-NPU 2.10的`Format(IntEnum)`。本轮同时修Python/C++ plain格式策略，保留stride/对齐/storage检查，并补上首例失败也能落盘的原始格式诊断。

无需再编译ASC或升级CANN：复用已编译的P NoPack库，更新源码后仅自动重编薄C++ bridge。用本次原版runner，撤销现场临时`.contiguous()`改动，沿用已有独立数学/Graph门禁即可。全部P融合仍在同一份源码里；不自动重启服务。

当前D TPOT15.6ms对纯C4 14.95ms作为有效基线保留。实际NoPack是否选中用完整kernel名及选路元数据确认，不能从延迟或已设置开关推断。
