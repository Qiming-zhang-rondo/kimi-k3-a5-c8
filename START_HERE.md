# 独立性能候选：batched KV-split + 有界Graph分支检查

本分支基于主分支c53736b的prefix controller热修；先按主分支任务完成P/D正确性验证。

内网agent执行 [BATCHED_SPLIT_PERF_TASK](framework_integration/BATCHED_SPLIT_PERF_TASK.md)。先从现有服务核对真实Graph/MTP/reader形状，再独立编译并验证数学、空split和Graph输入变化，之后才收完整reader A/B。

这不是已完成A5/服务验收的性能版本。不要自动安装到工作服务、改配置或启停服务；不要把历史prepared50us当成本分支服务性能。主分支sfa-framework-recent128继续用于当前P侧热修排障。
