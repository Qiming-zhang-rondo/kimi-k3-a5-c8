# 当前：端到端53%回退未达标，独立热路径优化候选

执行 [E2E_HOTPATH_PERF_TASK](framework_integration/E2E_HOTPATH_PERF_TASK.md)。本分支基于2cc1723，保留APC/PD/MTP/Graph/chunked prefill；包含prefix空闲快路、保守请求表上传复用、S4直接IO，以及默认关闭的tag/epoch批量预取。宿主测试不代表A5结果；先独立数学/空行/Graph/epoch门禁，再做无profiler的完整reader和端到端对照。不得自动启停用户服务，不以单算子赢过C4代替ITL/吞吐验收。
