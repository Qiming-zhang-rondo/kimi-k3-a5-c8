# 今天的任务 · 让 MXLLM 启动的 GLM 服务调用 Recent-128 算子

**从 MXLLM 真实启动入口接入。** 先核对 [续跑步骤](VA_TODAY.md#resume)，再用 [MXLLM 接入说明](VA_TODAY.md#mxllm) 将参数合入框架的最终启动命令。优先复用已有的双库，按实际调用栈解决接入问题。交付真实 worker 的 `mxllm_hooks` 状态、D 侧候选命中及服务对照。不要在静态检查或单算子 Graph 通过后结束。

**从 b0ee3a6 继续。** 已回传 Reader Graph 通过摘要，当前缺 MXLLM 接入和真实服务数据。按 [续跑步骤](VA_TODAY.md#resume) 复用两份已验证的库，先解开 `manual_port_required`。不要只返回同一份门禁摘要。

本分支 `glm/recent128-va-1214` 的执行入口是 [VA_TODAY.md](VA_TODAY.md)。请在内网已授权的隔离测试环境自主完成实际 VA 源码核对、接入、编译、精度验证、启动测试实例与性能对照。旧分支的 `--b-task` 已经完成，不能替代服务验证。

```bash
npu-smi info
python framework_integration/va_today.py inspect
```

- 只用已明确分配且空闲的 950DT。复用匹配的 CANN、torch_npu、VA 与 cloud_ops_turbo。没有空闲卡就先完成源码检查、独立构建和配置分析。禁止操作其他进程、生产服务、已安装包与其他人的代码。
- 实验对照固定历史 MXFP4、热区 BF16、原始 TopK。A 为当前 VA NoPack，B 为小 T Ascend C 优化，保留原始写入和传输。不要把固定形状的 Bfull 或 FP8 热环接到服务。每轮使用新目录，保留回退版本。
- 若实际 VA 或 MXLLM 有分叉，在私有副本定位同义入口并适配，记录文件与行号、选择理由、签名和调用证据。不能用删除格式、生命周期或精度检查的方式推进。
- 确认每个 D rank 的 Graph 回放命中新内核、无缓存故障、输出一致再报性能。未能跑通时报告首个阻塞及尝试，不用估算值补数。交付只包含获准的脱敏摘要，完整日志、模型、配置和私有源码留内网。

宿主测试使用 `python -m pytest -q -rs framework_integration/tests tests/test_single_pass*.py`。开发机已在 legacy 副本验证三处补丁和启动参数合并，PR199 和当前内网版本仍需核对。不要在桌面开启致命信号测试。设备故障时保留首次报错，暂停后续设备测量。
