# 当前 P chunked prefill：按真实 scheduler 生命周期修复和验收

这次改的是 Python 请求登记与失败取证，不改 attention kernel、不改 KV 布局，也不需要重编算子。先读本文件，再执行；旧报告的建议不能代替实际运行证据。

## 已知事实与本次改动

a5d95d7 中报告 `Nonzero request start needs acquire_request + prefix/PD import_tail first`。这个 guard **只处理热环池内不存在的请求 ID**；已有同 ID 的 continuation 本来就允许非零起点。因此报告中“同 ID 的 chunk2 被拒绝”尚缺 ID/lease 证据，不能通过删除 guard 解决。

现在在原 `execute_model` 之前、结束请求释放之后，使用官方 `scheduled_new_reqs[].num_computed_tokens` 登记真正从 0 开始的冷新请求。后续 cached chunks 复用该 lease/bank/epoch，不根据后续可变化的 input-batch CPU 长度重新判定出生。已导入的 PD/APC lease 不覆盖。非零新请求仍必须有真实 BF16 历史；绝不构造 ready 的空热环。

绑定异常会在现有 `sfa_recent128.diagnostics_path` 下生成一个小文件：
`request-lifecycle-failure-<pid>-<time>.json`。
包含脱敏请求 hash、scheduler NEW/CACHED/RESUMED 类型、官方起点、input-batch 起点、是否已有 lease、owner/lane 身份、finished 成员关系及 loaded runtime SHA。只在异常时写文件，无设备读回、无每层日志、无 prompt 内容。

## 更新实际 worker

1. 拉取本分支最新提交；通过现有成功安装的 manifest/source-profile 流程更新 runtime。必须包含新增 `scheduler_lifecycle.py` 与 `serving_runner.py`，不能只复制后者。
2. 沿用实际 MXLLM checkout、实际 source profile、原 expected hashes；不要退回默认旧 profile。使用新外部备份路径：
```bash
python framework_integration/install_overlay.py \
  --mxllm-root "$ACTUAL_P_MXLLM_CHECKOUT" \
  --source-profile "$ACTUAL_SOURCE_PROFILE" \
  --apply --update-runtime --replace-edited-runtime \
  --output "$NEW_EXTERNAL_BACKUP"
```
3. 新 runtime 需要重启 P worker。若 D 同时更新同一 runtime，也需重启 D；不要在仍运行的 worker 中声称新文件已加载。不重编 attention、不改 CANN 或 vendor 包。

## 一次小规模验证，不先跑整轮 GPQA

- 使用实际失败的长 prompt（报告约 13516 token），保留 chunked prefill，使每请求 chunk 真实受 4096 上限约束；总 budget、max_query_chunk、启动链每层覆盖值必须一致，以 worker 生效值为准。不要用 16384 大 chunk 或 max_num_seqs=1 冒充修复。
- 沿用内存可承载的现有配置；不盲增 gpu_memory_utilization。若无法在该 chunk 下启动，单独回报启动首错与有效配置，不继续修改 guard。
- 保留原 Graph/MTP/TP/CP/APC/P-D；不要关特性来获得 PASS。一次冷长请求先验证真实多 chunk，再做原并发的小批交错长请求，检查同 ID 各 chunk 的 bank/epoch 不变。不要新增每层 `.tolist()`、同步或 warning 来记录它们。
- 再重复同前缀请求，区分真正 APC 命中的非零 NEW 与同 ID cached continuation。当前没有已证明完成的 APC BF16 历史恢复闭环：若命中该分支，必须明确报 `NEW_NONZERO_REQUIRES_BF16_IMPORT`，不能伪装成 continuation，更不能仅关闭 APC 后宣称全功能通过。
- 若 P 完成长请求，保留现有 D READ 修复并验证实际 P→D tail imported + READ ret0；HTTP 有输出不等于 tail 已正确传输。不把 P 生命周期通过当作 D/APC 通过。

## 只回传一次小报告

成功：代码 commit、实际 PID、有效 chunk/budget/pool、真实 chunk 数、同请求 lease 连续性、APC/PD 分别结果、产物内网路径。
失败：上述 `request-lifecycle-failure-*.json`（已去 prompt 与原始请求 ID）及首个相关公共 runtime 异常帧；没有该文件则说明首错发生在何处。不要上传私有源码、头文件、完整日志或二进制。

由该文件可直接区分：
- 官方 NEW0 已登记后却找不到：owner/identity/释放生命周期缺陷；
- CACHED/RESUMED 没有 lease：已有请求状态丢失，不能从 C4 捏造 BF16；
- 官方 NEW 且起点 >0、无导入：APC/PD 历史恢复缺口；
- 已有 lease 但 tail_ready=false：真实 BF16 导入未完成；
- scheduler 无对应 ID：元数据绑定的请求列表与调度输出不一致。

宿主测试覆盖请求生命周期和负对照，不替代 A5 多 chunk、图执行、实际 BF16 写环/读取验证。
