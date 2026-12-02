# 当前：Q/RoPE打包融入attention reader的NoPack源码候选

阅读 [DIRECT_QUERY_FUSION_TASK](framework_integration/DIRECT_QUERY_FUSION_TASK.md)。新ABI3/208B入口直接加载原Q512/RoPE64到既有L1，取消独立pack kernel和中间GM写入。原ABI2、C4/BF16缓存、S4/S2计算、Head4归约及所有生命周期功能保留。

初版优化仅适用于T<=8/full64-head组/ND且满足stride对齐，其他形状明确回退旧packed路径；NoPack默认关闭，选用时加载权重前检查新库。源码和本地数学/布局测试不代表A5编译/数值/Graph或性能已通过，不承诺完整省掉17.21us。

本次只交付代码，不自动构建NPU、部署、启停服务或索要新的机测。当前16.0ms对纯C4 14.55ms的差距仍待实际改进。
