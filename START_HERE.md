# 当前任务：已确认并修正 Hot128 RDMA READ 参数顺序

内网 agent 只执行 [PD_TAIL_INTEGRATION_TASK](framework_integration/PD_TAIL_INTEGRATION_TASK.md)。已对照Mooncake C++绑定及原生C4：batch_transfer_sync_read必须先传本地D接收地址，再传远端P源地址。旧Hot128路径写反，连host复制fake也沿用了错误约定；本轮两个读取入口和测试均已修正。

目的buffer本来就来自注册arena，地址重复不能证明另分配了buffer；之前SERVER/CLIENT错误变化也可能是检查了角色颠倒的地址，不能据此认定注册根因。

仅更新D runtime的pd_mooncake.py与pd_tail.py（用原manifest流程一起同步），原参数启动新D worker，P保留进程。无需换包、改CANN或重编attention；不新增可选API，不再调Store buffer大小。

跑同一条真实P→D curl，再不同前缀短请求，必须READ_END ret0+tail imported且无KV-load-failure重算。保留原Graph/MTP/APC/并发与量化。宿主回归使用分离的本地/远端注册域捕获旧顺序，A5仍待验证；只推脱敏首错/计数和产物路径。
