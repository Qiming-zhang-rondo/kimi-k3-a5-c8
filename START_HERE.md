# GLM Recent-128 · vLLM-Ascend 接入和性能验证

**执行 [VA_TODAY.md](VA_TODAY.md)**，先看 [AGENTS.md](AGENTS.md)。本分支 `glm/recent128-va-1214` 基于 VA serving 源码 8e1534a。两版均用 MXFP4 历史和 BF16 热环，仅改变小 T 的 NoPack 读取。默认关闭，需隔离编译验证。A5 和真实服务结果待内网回传。

```bash
npu-smi info
python framework_integration/va_today.py inspect
```

---

以下保留早期实验记录，旧任务指令不适用于本轮。

## 历史 NoPack 格式修复

执行 [FORMAT_GATE_FIX_TASK](framework_integration/FORMAT_GATE_FIX_TASK.md)。直接原因是Python精确类型判断误拒绝Torch-NPU 2.10的`Format(IntEnum)`。本轮同时修Python/C++ plain格式策略，保留stride/对齐/storage检查，并补上首例失败也能落盘的原始格式诊断。

无需再编译ASC或升级CANN：复用已编译的P NoPack库，更新源码后仅自动重编薄C++ bridge。用本次原版runner，撤销现场临时`.contiguous()`改动，沿用已有独立数学/Graph门禁即可。全部P融合仍在同一份源码里；不自动重启服务。

当前D TPOT15.6ms对纯C4 14.95ms作为有效基线保留。实际NoPack是否选中用完整kernel名及选路元数据确认，不能从延迟或已设置开关推断。
