# 当前：已有14ms对23ms回退成立，交付源码优化，不追加用户机测

最新9168499的小kernel数量与源码的Q/RoPE双打包吻合。本轮直接修改代码，不要求用户继续测量来证明问题。

代码在独立分支`sfa-host-reduce-next`，commit `3efade7877e3120af2e531324766cad258714e42`。按 [HOST_REDUCE_SOURCE_DELIVERY](framework_integration/HOST_REDUCE_SOURCE_DELIVERY.md) 审阅：请求表真实native capture判定及空步复用、一次kernel路由构造、四head批量归约、一次Q/RoPE打包。实现文件以该候选分支为准，主分支此次只同步说明/证据，不替换正在使用的runtime。

470项框架宿主检查通过（跳过1项），实际归约VF宿主测试另1项通过；没有新A5性能结论。保留原attention、缓存布局和APC/PD/MTP/Graph/chunked prefill。不得自动构建或运行NPU、部署或启停服务，也不向用户要求补测。当前约23ms的性能仍未达标。
