# 内网执行任务 · MXLLM 实际接入 GLM Recent-128，跑真实请求

当前交付以 [P/D 共用库的完整步骤](framework_integration/UNIFIED_HOT128_VA.md) 为执行入口。P、D 加载同一个候选库 SHA256，并保留实际调度和传输设置。运行期验收包括 P 大 T、D 小 T 与大 T 的逐 rank 设备 trace，以及实际跨节点 KV 和热尾传输。

**接续 IR20261214000007 / 64c26d7。** 先读 [本轮执行步骤](VA_TODAY.md#resume)，按新入口 `stage_mxllm.py` 在独立目录接入。不要向旧目录直接 apply。此前 Reader Graph、双库校验已通过，尚无原生服务实测。上次报错包括旧包冲突、采集点不匹配、找不到两个 VA 源文件。请在实际 worker 环境自行排查并完成移植，使用真实 MXLLM 启动模板，验证 Decode 实际命中和精度，再做服务 A/B。

接单时记下本次任务 SHA。按现有内网回传通道确认接收和当前阶段，继续执行。最终在同分支回传获准脱敏的 `evidence/<任务短SHA>_va_results.json`。有阻塞时说明已尝试的具体修复、失败阶段与需要的资源，不要只重复旧的 inspect / verify 结果。

本分支 `glm/recent128-va-1214` 的执行入口是 [VA_TODAY.md](VA_TODAY.md)。请在内网已授权的隔离测试环境自主完成实际 VA 源码核对、接入、编译、精度验证、启动测试实例与性能对照。旧分支的 `--b-task` 已经完成，不能替代服务验证。

```bash
npu-smi info
git rev-parse --short HEAD
```

- 只用已明确分配且空闲的 950DT。复用匹配的 CANN、torch_npu、VA 与 cloud_ops_turbo。没有空闲卡就先完成源码检查、独立构建和配置分析。禁止操作其他进程、生产服务、已安装包与其他人的代码。
- 实验对照固定历史 MXFP4、热区 BF16、原始 TopK。A 为当前 VA NoPack，B 为小 T Ascend C 优化，保留原始写入和传输。不要把固定形状的 Bfull 或 FP8 热环接到服务。每轮使用新目录，保留回退版本。
- 若实际 VA 或 MXLLM 有分叉，在私有副本定位同义入口并适配，记录文件与行号、选择理由、签名和调用证据。不能用删除格式、生命周期或精度检查的方式推进。
- 确认每个 D rank 的 Graph 回放命中新内核、无缓存故障、输出一致再报性能。未能跑通时报告首个阻塞及尝试，不用估算值补数。交付只包含获准的脱敏摘要，完整日志、模型、配置和私有源码留内网。

宿主测试使用 `python -m pytest -q -rs framework_integration/tests tests/test_single_pass*.py`。开发机已在 legacy 副本验证三处补丁和启动参数合并，PR199 和当前内网版本仍需核对。不要在桌面开启致命信号测试。设备故障时保留首次报错，暂停后续设备测量。
