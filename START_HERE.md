# 当前：按已有14ms对23ms回退直接交付源码优化

本轮阅读 [HOST_REDUCE_SOURCE_DELIVERY](framework_integration/HOST_REDUCE_SOURCE_DELIVERY.md)。用户明确不追加机测：不要求补测证明回退，不自动部署、构建NPU或启停服务。

已写：真实native capture判定下的bank/epoch上传复用（含空DP步）；可选一次kernel的路由构造；可选四head批量归约器；Q/RoPE两次打包融合一次。原主attention、缓存布局、APC/PD/MTP/Graph/chunked prefill保留。

本次交付是源码和本地验证，没有新A5性能结论；不声称23ms已恢复14ms。默认开关与已实现入口详见说明。
