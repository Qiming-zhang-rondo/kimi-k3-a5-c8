# 当前先修a51a677：Graph dummy-run读取懒context崩溃

候选分支`sfa-e2e-perf-2cc1723`已推hotfix `84cf181be886dd70be4334df6c533eb050c434aa`。执行 [FORWARD_CONTEXT_HOTFIX_TASK](framework_integration/FORWARD_CONTEXT_HOTFIX_TASK.md)。这是本项目上传复用探测的Python问题；先确认真实forward context存在，才读VA懒代理。未知状态保留原上传，不关闭Graph/APC/PD/MTP/chunked prefill。

只更新当前overlay实际使用的serving_state.py并核对来源，复用已通过独立设备控制的prefetch库，不重编或覆盖工作.so。仍由用户手动启动服务。456项宿主检查通过、跳过1项；修复后的D启动尚待实机确认。

主分支此次只更新交接说明，未自动切换工作runtime。端到端ITL22.3ms vs纯C4 14.55ms仍未达标，待启动正确后按 [E2E_HOTPATH_PERF_TASK](framework_integration/E2E_HOTPATH_PERF_TASK.md) 做无profiler的公平对照，不以单算子胜出代替服务验收。
