# 将Q/RoPE打包融入reader：NoPack源码候选

本文记录724小T初版。当前P侧大T原生S1扩展和设备执行入口见[P_PREFILL_NOPACK_TASK](P_PREFILL_NOPACK_TASK.md)；初版已由内网报告构建及小T数学/Graph门禁通过，不等于大T新路径已验证。

用户要求优先处理当前17.21us的独立query-pack。本次实现不是再调一个外部pack：新attention入口直接将原始NoPE512和RoPE64搬入原来的D576 L1 Q tile，取消独立pack launch及中间packed GM写入。原S4/S2 attention计算、KV读取、softmax、Head4归约和缓存布局不改。

## 实际实现

- 新入口`qsfa_recent128_batched_kv_split_attention_nopack`。
- 在既有`PrepareLeftMatrixBmm1QSFA`的首次S2 Q加载中，NoPE512搬到L1起点，RoPE64搬到`512*align16(M)`元素偏移；M64时为32768个BF16元素。两次搬运完成后才发原来的MTE2→MTE1就绪通知，后续S2循环继续复用同一L1 Q。
- 用已经验证映射的`kvSplitGlobalRow`取全局TND行，不用request-local s1oIdx或AIV专用attentionOutOffset。
- 新Cube实现是隔离副本；原native Cube文件未改。没有新增UB/L1缓冲、第二次attention或跨核spin/barrier。
- 新增ABI3/208B descriptor：原160B serving指针集＋RoPE指针＋四个BF16元素stride＋head范围。旧ABI2/160B、tiling112B、缓存与所有旧入口保留，不能混传descriptor。
- Bridge直接绑定原始Q/RoPE，逐次读取host stride，检查完整storage span、ND物理格式及输出不重叠，并记录全部输入和workspace的stream生命周期。没有额外Q buffer/copy/cat。
- Python预热时同时准备独立NoPack plan和旧plan；符合条件时直接调用NoPack，跳过pack/copy。两种plan的sticky fault都纳入原验收，不能由切换路径隐藏旧fault。

## 初版适用范围与明确回退

初版直接读取仅用于真实S2/S4的小T bucket（T<=8、物理cold pool>=2048），完整64-head组（local H是64的倍数），Q/RoPE feature stride为1、正且16元素对齐的T/H stride、32B对齐地址和**物理ND格式**。head stride、地址范围按接口位宽检查。ND检查使用已核实的TorchNPU2.10 host descriptor API，不发格式转换kernel。

其他情况继续现有packed reader：H16/65等尾组、大T/chunked prefill、非ND或未知格式、不合适的stride/对齐均保持功能，通过`direct_query_fallback_reason`说明原因。这些是本候选优化的适用范围，不是关闭APC、PD、MTP、Graph、chunked prefill或并发功能。不能把回退的成功误称NoPack已运行。

## 接口与启用方式（当前不自动执行设备任务）

新增构建选项`QSFA_BUILD_BATCHED_SEPARATE_QUERY=ON`，默认OFF，依赖原三个QSFA_BUILD能力同时ON；Head4/tag预取选项沿用已验证值。复用同一匹配SDK/ASC工具链，使用全新构建目录，不能覆盖工作库或升级CANN。

新库应有：

```text
QsfaBatchedKvSplitNoPackAbiVersion() = 3
QsfaBatchedKvSplitNoPackBuffersBytes() = 208
QsfaBatchedKvSplitNoPackTilingBytes() = 112
QsfaBatchedKvSplitLaunchNoPack
```

框架读取`SFA_RECENT128_DIRECT_QUERY=1`显式选择候选，默认0。要求`single_pass_kernel=batched_kv_split4`；加载权重前检查新API并加载独立bridge。选择NoPack但只提供旧库会提前失败，不偷偷回退并宣称成功。原两个host融合开关可以保留，直接路径优先；fallback才使用现有pack。

独立runner新增`--require-direct-query`：对S2/S4、完整64-head测试形状必须真正选中NoPack，否则报错；大T/尾组保留明确的旧路径控制。每个结果保留Python选中入口，不冒充最近Graph replay证据。仍可用原FP64数学、empty-prefix、poison-invalid-topk、坏epoch和固定地址Graph变输入控制；若用户后续安排设备验证，先走独立门禁，不重新搭APC/PD，不直接跑全模型找编译问题。

本轮只交付源码/本地检查，不自动部署、构建NPU或启停服务，也不另向用户要求补测。

## 当前证据边界

实际C++ ABI/偏移helper及独立完整NZ图像验证覆盖多global row、head组、dense/padded/token-head转置stride和同存储数据更新；Python检查覆盖零pack/copy、原Q/RoPE透传、invalid行、fallback、fault和旧ABI兼容。具体宿主计数见`evidence/direct_query_fusion_host.json`。

新ASC/Torch-NPU bridge尚未在A5编译，新的数值/Graph/性能未验证。内部Q搬运由一次变为两次，因此不能承诺完整省掉17.21us；仍有独立Head4归约，不把它称为已融合消失。16ms与14.55ms的实际服务差距仍未宣布解决。

本地另保留`SFA_RECENT128_QUERY_PACK_LAYOUT=rows4/native_concat`的低风险打包候选（默认flat），仅作为fallback实现选择；它们不等于NoPack融合，也没有新的A5收益结论。
