# 当前：端到端回退未达标，执行独立热路径候选验证

最新2cc1723结果：ON-S4 ITL22.3ms，OFF14.55ms，回退53.3%；当前未达验收，不能以单算子改善宣布成功。

真实代码候选已推送到独立分支 `sfa-e2e-perf-2cc1723`，commit `81645f3f1d7193450cfe5ffd2d368c4866f570d8`。主分支本次只更新任务说明，不自动替换工作runtime或启停服务。内网agent另建payload checkout，按 [E2E_HOTPATH_PERF_TASK](framework_integration/E2E_HOTPATH_PERF_TASK.md) 先完成独立设备门禁，再准备用户安排的端到端对照。

候选包含APC空闲快路、保守请求表上传复用、S4直接IO及默认关闭的tag/epoch批量预取。453项宿主检查通过、跳过1项；A5编译/UB/数学/Graph/性能尚未验证。保留APC、PD、MTP、Graph、chunked prefill；不覆盖工作库，不关闭功能换成绩。
