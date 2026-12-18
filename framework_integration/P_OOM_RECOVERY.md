# P 侧运行时 OOM 恢复

## 判定

`cedbeaa` 已定位并修复先前启动脚本的空行。故障当时实际 TP1，模型创建权重时 OOM。此后 P 的 TP8 已恢复。16:01 第一个 NPU OOM 出在公开 VA 的 DSACP `_finalize_o_proj`，原路径创建 372 MiB 的 all-gather 输出，设备只报 379.68 MiB 空闲。17 点相同 `gpu_memory_utilization=0.95` 下又报 OOM 和 APC 异常，且这一轮没有 Mooncake put 错误。先处理 P 的设备显存预算。 [16:01 首错](../evidence/p_chain_1601.json) · [17 点复发](../evidence/p_recurrence_1706.json)

启动 profiling 使用 dummy forward。已审阅的 eager 路径没有覆盖真实 DSACP prefill 的 full O-projection gather。默认 KV 预算根据 profiling 计算。初始化时计入的静态分配和实际请求的临时峰值要分开。 [VA worker 预算](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/worker/worker.py#L567-L634)

## 本轮执行

1. 在现场已验证的 TP8 外层启动脚本，把 **P 的 `--gpu-memory-utilization` 设为 `0.88`**。最终 argv 保留一个该参数，核对未设置固定 `--kv-cache-memory-bytes` 覆盖。其余沿用 [P 分块配置](P_CHUNKED_PREFILL_RECOVERY.md) 和原 APC、DSACP、PD 设置。D 维持现有服务。91.75 GiB 的卡从 0.95 降到 0.88，默认 KV 预算名义少约 6.42 GiB/卡，是否够用看实测。
2. 启动手段沿用现场已验证入口，记录本次 P PID、TP0–TP7、实际 util、启动后的可用 KV bytes/blocks 和各卡 HBM。实际使用受管 overlay 时，将 runtime 更新到本提交，再启动 P。
3. 经同一代理先验证原 11,452-token 请求和重复前缀，再测并发 8。该轮完成、队列清零后，复跑原并发 32 负载。每组记录成功完成数、结束时 running/waiting、首个异常和 HBM 低水位。若再出现 OOM 或 requests 长时间不推进，结束该轮并保留本次日志；`/health=200` 只记录为探活状态，压测有效性由真实请求完成判断。
4. 对比纯 C4 时，P 两组使用相同的 util、分块和调度参数。稳定后如需回收 KV 容量，另做单变量对照。

## APC 异常收尾

运行一步在未提交 prefix capture 时异常退出，runner 会在匹配的 Mooncake 子连接器上撤销仍在排队的 capture，再抛出该步原始异常。已发出的复制及完成事件按原协议处理。因此本修复阻止未提交 capture 在下一步盖住首错。TP collective 或 worker 已故障时，仍由引擎处理该次请求失败和 worker 退出。设备侧 OOM 和卡住的请求需要用上述预算与真实请求验证覆盖。

## VA 临时输出复用候选

[VA 补丁](patches/va_c09_dsacp_gather_output.patch) 面向公开 VA `c09d3e20`。当 P 使用 eager、全 TP 的目标形状等于已有连续输出且 dtype/device 一致时，复用 VA 的 `all_gather_async` 用原 HCCL group 直接写到输出，省掉同形状的临时分配及复制。需要截除 TP padding、走 Graph 或其他角色时使用原路径。

先取得 0.88 下的稳定基线，再在隔离 P 框架副本用 `git apply --check` 核对匹配源码并应用候选。在相同 util 和输入上对照 TP 对齐及带 padding 两组输出，再看真实长请求、峰值显存和 TTFT。候选已通过宿主分支对照及补丁检查，A5 HCCL 与性能尚待实测。
