# 当前：只准备关闭APC的排障配置，用户手动启动

用户同意临时关闭APC隔离验证PD。内网agent只执行 [CONFIG_ONLY_HANDOFF](framework_integration/CONFIG_ONLY_HANDOFF.md) 顶部例外：准备P/D APC关闭配置，保留当前其他参数；不更新runtime、不启动/重启/停止服务、不发测试请求。改完报告差异后停下。

新设计59126c3未接入运行路径，本轮不需要它。原P/D runtime需包含b58a68a回收修复，版本缺项只报告。用户启动后先测试端并发1，确认D读取/导入和P槽归还；此阶段成功也不代表APC适配完成或与原C4性能等价。

---

# 本轮只改配置：用户手动启动服务

内网 agent 只执行 [CONFIG_ONLY_HANDOFF](framework_integration/CONFIG_ONLY_HANDOFF.md)，配置改完就停。禁止自动启动/重启/停止服务、发curl、跑GPQA/benchmark、更新runtime或重编算子。用户手动拉起并通知后，才恢复PD验证。

保持当前P32请求池/Q1024的功能排障方案，清理启动链覆盖；测试端并发1不等于服务max_num_seqs=1。D只核对并保持原验证配置。磁盘runtime缺项只报告，不自行更新。

下方保留历史任务，涉及启动/重启/请求执行的步骤本轮均暂停。

---

# 当前任务：P 发布槽耗尽，修复完成通知与槽回收时序

内网 agent 执行 [PD_SOURCE_LIFETIME_TASK](framework_integration/PD_SOURCE_LIFETIME_TASK.md)。已找到新 pin 早于原生完成通知消费的回收缺口，并补上槽真实占用时的有界背压；D 等待新 source 时不再占用全局锁，以便旧请求继续 import/ACK。

本轮必须更新并重启 P/D 双方 runtime，包含新增 pd_send_progress.py；不用重编算子或换 CANN。保留 READ 参数顺序修复。先连续两条不同前缀的真实 PD 请求，再 5 条小批，要求 READ ret0 + tail imported + P SOURCE_RELEASE。不可仅凭请求 ID 或 sends 判定 D 已收。

不扩大 pool 掩盖释放缺口。当前 pool1/Q16384 只验本轮生命周期，不代表并发8或多 chunk 已通过。30秒仍没有真实完成/ACK时保留旧数据并显式报错；异常断连的自动取消恢复尚未实现，不宣称所有传输故障已可恢复。

---

# 当前任务：修复 P 多 chunk 请求登记，自动区分续算与 APC/PD 恢复

这轮是框架接入生命周期的问题，不是请求不合法。内网 agent 执行 [CHUNKED_PREFILL_TASK](framework_integration/CHUNKED_PREFILL_TASK.md)。新增 scheduler_lifecycle.py，冷请求按官方 scheduled_new_reqs 的出生起点 0 在 execute_model 入口登记；续 chunk 保留 lease/bank/epoch。非零新请求仍需真实 BF16 历史，不能把 APC/PD 缺口伪装成续算。

更新实际 P runtime（新增模块一起同步）并重启 P；无需重编算子/换 CANN。保留原 Graph/MTP/APC/P-D，不用 chunk16384 或 max_num_seqs=1 绕过。先一轮真实多 chunk 及少量交错请求，失败会自动写小型 request-lifecycle-failure-*.json，不上传私有代码/大日志。宿主生命周期测试通过，A5 首错根因及修复效果仍需此轮证明；没有宣称 APC 历史恢复已经完成。

---

# 当前并行排查：P 压测首错，D 地址顺序修复验收

用户补充：短单curl成功，但性能测试打挂P；max_num_batched_tokens=8192。内网 agent 先执行 [P_PERF_FAILURE_TASK](framework_integration/P_PERF_FAILURE_TASK.md)，从同一轮已有P日志一次收齐首个致命异常、有效配置和已记录形状。当前没有这轮P首错证据，不直接断言OOM或chunk超限。

默认max_query_chunk=1024，总budget8192不能替代per-request chunk上限；DSACP写环仍处理全局token，不能按TP除。直接放大Q会放大ring显存，因此先取证，不盲改参数/关功能/重跑整轮压测。本次仅文档任务，不需更新或重启P服务。

D的READ地址顺序修复仍沿 [PD_TAIL_INTEGRATION_TASK](framework_integration/PD_TAIL_INTEGRATION_TASK.md) 验证真实READ ret0+tail imported；P压测故障与D传输错误分别定位，不互相替代。

---

# 当前任务：已确认并修正 Hot128 RDMA READ 参数顺序

内网 agent 只执行 [PD_TAIL_INTEGRATION_TASK](framework_integration/PD_TAIL_INTEGRATION_TASK.md)。已对照Mooncake C++绑定及原生C4：batch_transfer_sync_read必须先传本地D接收地址，再传远端P源地址。旧Hot128路径写反，连host复制fake也沿用了错误约定；本轮两个读取入口和测试均已修正。

目的buffer本来就来自注册arena，地址重复不能证明另分配了buffer；之前SERVER/CLIENT错误变化也可能是检查了角色颠倒的地址，不能据此认定注册根因。

仅更新D runtime的pd_mooncake.py与pd_tail.py（用原manifest流程一起同步），原参数启动新D worker，P保留进程。无需换包、改CANN或重编attention；不新增可选API，不再调Store buffer大小。

跑同一条真实P→D curl，再不同前缀短请求，必须READ_END ret0+tail imported且无KV-load-failure重算。保留原Graph/MTP/APC/并发与量化。宿主回归使用分离的本地/远端注册域捕获旧顺序，A5仍待验证；只推脱敏首错/计数和产物路径。
