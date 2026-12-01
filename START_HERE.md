# 当前：接入并验证batched S4，只替换reader

**31fe8cc已回报服务trace选中新S4。当前先执行 [S4_SERVING_COMPARE_TASK](framework_integration/S4_SERVING_COMPARE_TASK.md)，整理正在运行的aiperf与实际T/H/S/AIC、同期C4证据；不要重复编库或重启。服务109.71us不能直接和历史B1的50.31us/纯C4 80.99us判输赢，完整reader与TPOT仍看实际结果。** 下面构建流程保留供未部署/独立验证使用。

内网agent执行 [BATCHED_SPLIT_DEPLOY_TASK](framework_integration/BATCHED_SPLIT_DEPLOY_TASK.md)。主分支已含可选`batched_kv_split4`代码，原`batched_v4`默认保留。不要只把名字改成旧B1 `kv_split4`；新库/bridge/配置必须匹配。

先独立构建并通过数学、空分片、多请求和Graph门禁，再准备服务候选，由用户手动启动。必须提供真实库SHA、选中计划和split/reduce任务证据，不能以“配置写了”冒充已部署。当前没有新A5性能或GPQA结论。

C4缓存、BF16热环、APC、chunked prefill和PD合同不重做；保留c53736b控制器热修。当前主分支不合入独立性能分支的host快路，避免混变量。

若仍有controller错误，先按 [PREFIX_CONTROLLER_HOTFIX_TASK](framework_integration/PREFIX_CONTROLLER_HOTFIX_TASK.md)；trace解释见 [DECODE_TRACE_NEXT_TASK](framework_integration/DECODE_TRACE_NEXT_TASK.md)。不自动启停服务、不换CANN/vendor、不上传私有源码或大dump。
