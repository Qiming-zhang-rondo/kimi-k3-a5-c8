# 当前：归约设备控制已返回，回补现场include修复

最新a838170报告：Head4/tag-prefetch库已编译，ABI2、两个Enabled标记为1；Graph+poison-invalid-topk独立矩阵22/22、18/18、18/18通过。FUSED_ROUTES与FUSED_QUERY_PACK两项Python融合开关尚未验证，没有新端到端性能结论。

候选代码在`sfa-host-reduce-next`，最新include修复commit `d3fb5ece1cf66e8c3abf8783ee34cf6b5fd0996f`。wrapper已显式包含kv_split_reduce_api.h，和内网实际修复一致；现有已成功编译并通过控制的库不用为这个源文件同步重复构建。

见 [HOST_REDUCE_SOURCE_DELIVERY](framework_integration/HOST_REDUCE_SOURCE_DELIVERY.md)。主分支此次仅同步说明和返回证据，不自动部署、不启停服务、不安排新的机测或要求用户补测。当前14ms对23ms的端到端回退仍未达到目标。
