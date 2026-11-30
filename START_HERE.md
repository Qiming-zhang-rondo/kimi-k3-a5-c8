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
