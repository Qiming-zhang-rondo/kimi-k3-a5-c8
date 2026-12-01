# 当前：端到端53%回退未达标，独立热路径优化候选

**a51a677启动错误先执行 [FORWARD_CONTEXT_HOTFIX_TASK](framework_integration/FORWARD_CONTEXT_HOTFIX_TASK.md)**：本次仅Python捕获状态探测修复，先检查真实forward context是否建立，保留Graph/APC等功能；复用现有已测prefetch库，不重编设备代码，仍由用户手动启动服务。

执行 [E2E_HOTPATH_PERF_TASK](framework_integration/E2E_HOTPATH_PERF_TASK.md)。本分支基于2cc1723，保留APC/PD/MTP/Graph/chunked prefill；包含prefix空闲快路、保守请求表上传复用、S4直接IO，以及默认关闭的tag/epoch批量预取。宿主测试不代表A5结果；先独立数学/空行/Graph/epoch门禁，再做无profiler的完整reader和端到端对照。不得自动启停用户服务，不以单算子赢过C4代替ITL/吞吐验收。
