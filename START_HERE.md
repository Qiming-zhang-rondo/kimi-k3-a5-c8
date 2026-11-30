# 当前只改配置：移除Store子项，保留Mooncake PD，用户手动启动

内网agent立即执行 [CONFIG_ONLY_HANDOFF](framework_integration/CONFIG_ONLY_HANDOFF.md)，完成配置差异后停下。P/D保留APC关闭；保留外层Multi及原MooncakeConnectorV1完整配置，只移除AscendStoreConnector子项。Store是独立KV池前缀复用，不受vLLM APC开关控制；移除它不删除Mooncake PD通道，但本轮不算Store/APC功能通过。

已提供 `framework_integration/prepare_pd_only_config.py`，生成新JSON，不覆盖原文件、不打印配置密钥。实际启动链必须引用新配置。未知别名直接报告，不重命名/重注册，不改端口/角色/量化/Graph/MTP/现有可启动池与chunk。

不启动/重启/停止服务、不发请求、不更新runtime或重编算子。服务由用户手动拉起。新compact设计尚未接入，这轮不使用。

用户启动后再按 [PD_SOURCE_LIFETIME_TASK](framework_integration/PD_SOURCE_LIFETIME_TASK.md) 的读取/导入/释放要求验证；先测试并发1，再2/4/8。历史任务里涉及自动执行的步骤不适用于当前配置准备阶段。
