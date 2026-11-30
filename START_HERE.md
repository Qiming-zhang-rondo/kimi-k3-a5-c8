# 当前任务：只修 D 的 client 注册清单，保留 P

内网 agent 执行 [PD_TAIL_INTEGRATION_TASK 顶部](framework_integration/PD_TAIL_INTEGRATION_TASK.md)。83a34e4 的错误已变为D本地目标内存校验。6affc06 的P侧buffer/segment size0日志属于Store自身初始化，不代表arena为0。

新候选在最外层Multi的全部KV/arena注册成功后、请求准入前，对D实际native接收引擎一次性刷新旧客户端连接，让重连带上完整本地登记；P/OFF不执行，不逐请求重连。D读取使用native thread.engine及其原executor设备上下文，并有完整同引擎/同设备检查。

先在D原环境跑只读 check_pd_client_capability.py：必须实际支持disconnect_all_peers，不创建引擎/加载模型/断连接。缺方法则保留当前服务并只回传capability，不盲升包或猜替代接口。支持后只更新D候选runtime、原参数启动新worker；P不重启。

验收：CLIENT_REFRESH_DONE calls1 ret0 → READ_END ret0 → tail imported，无load-failure重算。224项框架检查通过（另1项本地source fixture跳过），23项传输/arena检查通过；A5待验。推脱敏计数、首错、capability与产物目录，不让用户转述私有源码/大日志。
