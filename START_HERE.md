# 当前任务：P侧TTFT已安排，补一次短D侧TPOT profiling

用户2026-12-02已明确授权这轮profiling。执行 [TPOT_PROFILE_TASK](framework_integration/TPOT_PROFILE_TASK.md)，复用当前已跑通的FULL PD配置和现场已验证的profiler触发方式，只采稳定decode短窗口；不要重跑50请求，不为OFF对照重启服务，不改runtime/CANN。

重点读取当前Head4归约、融合Q/RoPE打包、融合路由、剩余copy/H2D/同步，以及可用CPU/runtime时间线和MTP计数。未取得的字段写UNKNOWN，不逐项让用户补日志。TaskID不能证明eager，旧归约18.78us不能代替新归约；不把81倍算子差额直接当TPOT。

新增只读collect_decode_profile_excerpt.py从现有CSV/可选metrics生成<=100KB摘要，9项测试通过。helper可单独导出，不切换服务source_root的工作checkout。只提交小摘要及有限原始CPU行，原始大trace留内网。

当前无profiler结果：热窗TPOT16.0ms，纯C4参考14.55ms；仍有优化目标。P侧TTFT报告由用户已安排的采集继续返回。新的profiling仅作诊断，不替换正式性能数字；内网agent不自动启停服务。
