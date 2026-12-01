> **当前紧急优先：修复P侧prefix controller缺失。** 内网agent先执行 [PREFIX_CONTROLLER_HOTFIX_TASK](framework_integration/PREFIX_CONTROLLER_HOTFIX_TASK.md)，只准备Python热修、由用户手动启动P/D并验证APC。暂停下文配置基线与性能实验；不得吞回执或关闭APC硬过。新的KV-split性能候选尚未A5验收，不在这次热修部署中。

> **最新优先任务：用户要求先准备同条件纯C4基线。** 内网agent执行 [MATCHED_C4_CONFIG_TASK](framework_integration/MATCHED_C4_CONFIG_TASK.md)，P侧1024 token预算、服务max_num_seqs32，D保持对应ON预算；只准备配置，P/D由用户手动启动。暂不自动安装下文APC候选或运行性能测试。

# 当前任务：APC + Store + PD recent128 完整候选，先统一预检，再由用户手动启动

内网agent执行 [PREFIX_FULL_FEATURE_ACCEPTANCE](framework_integration/PREFIX_FULL_FEATURE_ACCEPTANCE.md)。本轮补齐真正运行代码中的配对前缀缓存，不再继续发布“关APC/移除Store”的试验作为完整交付。

- 保留当前已跑通基线及现有 CANN/vendor/MXFP4/QLI/Graph/MTP/并发参数。新候选用独立runtime、配置与报告路径；不覆盖工作版本，不自动启动/停止服务。
- 本地APC和Store的C4命中必须与本引擎同边界的BF16快照配对；没有配对时正常miss/recompute。BF16跨节点Store持久化尚未实现，不能宣称外部Store命中率和性能不变。
- 先一次核对38个固定源码合同和P/D配置，再对每个实际ring_capacity运行小型Capture/Restore设备检查，成功后才安装候选。内网agent整理两条真实启动命令，用户手动同起P/D一次。
- 代码具备TP/all-rank READY、prefix restore、Store命名空间、PD去重、chunked prefill生命周期和MTP层完整性检查；A5编译/服务/性能/GPQA仍需验收。本次不部署compact/ABI2实验设计。

历史 [CONFIG_ONLY_HANDOFF](framework_integration/CONFIG_ONLY_HANDOFF.md) 仅留作已跑通回退基线，不是本轮默认任务。不得擅自停止占卡服务、升级CANN或上传私有源码/权重/大dump。
