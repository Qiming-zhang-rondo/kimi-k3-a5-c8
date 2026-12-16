# 核对当前 GLM hot128 实际 head 数和入口

上次报告的 `--heads 8` 是测试输入。先从实际 worker 读取真实的 `impl.local_num_heads`，然后判断服务能否命中 NoPack。模型、TP、batch、Graph、MTP 和缓存配置用现场原值。

1. 用本提交的 `framework_integration/collect_decode_state.py`，在已经运行的隔离测试实例上，通过现有 worker RPC 调用 `collect_live_decode_state`。同步入口可用 `engine.collective_rpc(collect_live_decode_state)`，异步入口按现有控制代码等待返回。P/D 分别采集所有实际参与服务的 rank。先用真实请求预热，再采集一次。该回调只检查已经存在的服务状态。
2. 对每个 main/target reader 记录 `states[*].reader_geometries[*].local_heads`、`padded_heads`、`states[*].direct_reader_libraries[*].library_sha256` 和 `va_b_reader_version`。若同时看到 draft 的几何，单独列出。记录 `python_last_calls_not_replay_evidence` 中的 `tokens`、`kernel_entry`、`direct_query_requested`、`direct_query`、`direct_query_fallback_reason`。该字段是最近一次 Python 选路快照。Graph 设备侧执行仍以 profiler trace 为准。
3. 若主模型的真实 `local_heads` 不是 64 的倍数，确认快照是否为 `requires_full_64_head_groups`，并查实际 trace 的 packed 入口。当前候选会用已有补齐路径继续计算 hot128。这种部署的 NoPack 门禁应记录为不适用，保留原始 head 数，不另传 64 来获得通过。真实 H 是正的 64 的倍数时，用该值跑 `va_today.py gate --extended-batches`，并按 [统一接入步骤](UNIFIED_HOT128_VA.md#3-用真实请求验证库内核和缓存) 核对实际形状。
4. 真正命中优化需要实际 D 小 T 窗口出现 `qsfa_recent128_batched_kv_split_attention_nopack_b_reader`。P 或 D 的大 T 在支持 NoPack 时使用 `qsfa_recent128_batched_serving_nopack`。库文件名、构建成功和健康检查只能作为各自的阶段证据。

每个 rank 回传一小行，附角色、实际 H、T、候选 SHA、选路原因、实际设备符号或 `pending`。脱敏摘要提交 GitHub，私有路径、完整日志和环境留在内网。暂时没有分配机时可先从已有 worker 回传和 profiler 记录查真实 H，标明证据来源。
