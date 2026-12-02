# 当前交付：NoPack直接Q/RoPE→L1，取消独立query-pack

用户要求将当前17.21us pack融入reader。真实代码已推`sfa-host-reduce-next`，commit `724c0e4a237405865d0da826f48cece7fb9a8257`。阅读 [DIRECT_QUERY_FUSION_TASK](framework_integration/DIRECT_QUERY_FUSION_TASK.md)。主分支此次仅同步交接说明和宿主证据，不替换工作runtime。

新ABI3/208B入口`qsfa_recent128_batched_kv_split_attention_nopack`直接加载原Q512/RoPE64到既有L1，独立pack kernel及中间GM写入为0；仍一次attention加一次Head4归约。原ABI2、C4/BF16布局及APC/PD/MTP/Graph/chunked prefill保留。

构建新库选项QSFA_BUILD_BATCHED_SEPARATE_QUERY=ON，worker选项SFA_RECENT128_DIRECT_QUERY=1，均默认关闭。T<=8/full64-head组/ND和合适stride对齐使用新路径，其余明确回退旧packed reader。选择NoPack但缺新库会加载权重前报错，不冒充已启用。

交付包487项宿主检查通过（跳过2项已有fixture），实际Head4 VF测试另1项通过；22个Git blob已逐项核对本地SHA。尚无新A5编译、数值、Graph、性能结果，不承诺完整省掉17.21us或已消除16ms对14.55ms的差距。

本轮只交付源码，不自动构建NPU、部署、启停服务或另索机测。独立验证接口和严格实际选路检查已备好，后续设备操作由用户安排。
