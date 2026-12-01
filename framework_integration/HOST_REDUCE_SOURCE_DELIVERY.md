# 按现有14ms对23ms结果直接优化，不追加用户机测任务

用户明确不再为证明回退补测。本轮接受当前服务明显未达标，直接交付源码改动；不要求更干净的结果才开始修，不自动构建/运行NPU或启停服务。本文件是实现交付说明，不是新的压测清单。

## a838170返回的进展

内网已在开启Head4和tag-prefetch的库上报告ABI2、两个Enabled标记均1，独立设备default/empty-prefix/prefix257矩阵分别22/22、18/18、18/18通过，带Graph和poison-invalid-topk。这是已返回的设备证据；本地未自行运行NPU。报告中的wrapper漏加`kv_split_reduce_api.h`已按现场实际修复回补，不改数学或接口，现有已成功产物不需要仅为同步这个include重复编译。

FUSED_ROUTES和FUSED_QUERY_PACK两项开关尚无设备验证或性能结果，不与上述归约通过混为一谈。Q/RoPE开关本身可由现有直接调用ServingReader的smoke触发，并非技术上必须先加载模型；但本轮不新增用户验证任务。

## 本轮实际修改

### 1. 恢复真正有效的请求表上传复用

之前的context保护会在dummy metadata未建立forward context时永久关闭缓存，导致后续稳定decode仍做两次H2D。现在只使用真正的`torch.npu.is_current_stream_capturing()`判断上传是否可能成为Graph节点，不再读取VA懒代理。

同lane/同stream且完整bank/epoch表未变时，省掉两次上传。全-1空请求表也允许精确复用，避免空DP步重复上传。首次、换请求/顺序/epoch、active与empty切换、换stream都会上传；实际capture或捕获状态未知仍强制原上传并永久禁用复用，以免Graph回放写表后CPU签名失效。请求所有权、epoch安全和各lane存储隔离不变。

### 2. 路由构造约20个小操作合成一次kernel

新增`serving_routes.py`，将边界查找、token到request映射、position/valid筛选、bank/epoch索引和无效行清理合并，直接写原来预分配的固定device buffer。原Torch实现保留。

实验开关`SFA_RECENT128_FUSED_ROUTES=1`在state初始化时读取一次，routing lanes继承；默认0。启用后使用容器现有匹配Triton，不安装依赖。NumActual作为运行时参数，不按具体数值创建新编译签名，使用官方[JIT do_not_specialize API](https://triton-lang.org/main/python-api/generated/triton.jit.html)。原始corrected positions、query boundaries和valid仍每次读取，不缓存计算结果。首次静态签名须在已有warmup阶段准备，不在capture中首次JIT。此约束不等于已完成实际Graph验证。

### 3. 新的四head批量归约器

新增独立`kv_split_reduce_head4.asc`，原归约文件未改。以前每head单独搬max/sum、小块partial O并经Scalar读取统计量；现在一组4head批量搬入UB，一个VF完成稳定合并，再批量Cast和写出，减少循环、DMA发令和Scalar同步。

实际计算与workspace格式不变：FP32 normalized partial O/max/sum，稳定指数差，空片先屏蔽NaN再相乘，最终一次BF16舍入。仍为attention+reduce两次launch，**没有声称消灭整次归约，也不保证省掉18.78us**。相比旧实现会批量读取已分配的空片O，因此空片比例不同可能影响收益；正确性与性能都仍需设备验证，当前不向用户要求执行。

独立构建选项`QSFA_BATCHED_REDUCE_HEAD4=ON`，默认OFF；仅作用于batched split新入口，统计量请求/S1使用旧归约，原B1和旧batched入口保留。仍使用固定16 AIV，不引入跨核spin/barrier。实际trace名称为`qsfa_kv_split_reduce_head4_fp32_states`。

新标记`QsfaBatchedKvSplitReduceHead4Enabled()`和Plan配置报告实际归约入口。bridge通过可选弱符号读取标记，旧ABI2库缺标记时继续使用旧归约。新增header已列入bridge源码哈希和预检查，防止源/库混用；Mac验证弱导入与0/1标记，Linux实际旧库动态加载仍未实证。

### 4. Q/RoPE两次打包合成一次

9168499报告的ViewCopy数量与源码每组两次`copy_`吻合。新增`serving_query_pack.py`，一次kernel把所有head组的Q和RoPE写入原有`[groups,T,64,576]`固定scratch，同时覆写零填充head，省掉原来的两次分开打包。外部输入/缓存布局不改，不使用额外Concat中间张量。

开关`SFA_RECENT128_FUSED_QUERY_PACK=1`在reader初始化时读取，默认0；仅batched split真正S>1时使用，旧reader及大T fallback保持原两次复制。各reader/bucket拥有独立packer状态，沿用原串行workspace reservation，不会与另一reader的开关状态混淆。首次输入stride签名在warmup阶段准备，forward不分配device buffer、不读取device值。

这减少的是明确存在的节点。报告中按每节点假定10–20us来外推3–6.5ms host耗时并非已测收益，尤其Graph中不等于每节点一次Python提交；本轮不以这项估算承诺TPOT。也没有把归约不安全地塞入attention跨核同步。

## 保留的功能与当前状态

不改变C4/BF16布局、QLI、量化参数、APC/PD/MTP/chunked prefill、Graph开关或调度并发。保留既有prefix空闲快路、S4直接IO和tag预取候选。源码改动不代表已消除23ms与14ms的差距。

本地检查执行实际路由kernel函数体的整数/内存语义，以及实际head4 VF函数体的S2/S4稳定合并、不同head、空片/NaN、极端logit偏移。宿主模拟不能验证ASC/Triton lowering、DMA同步、UB资源、实际Graph回放或性能。具体计数见`evidence/host_reduce_source_host.json`。

内网agent本轮只审阅/拉取源码，不自动部署、不新开NPU任务、不向用户索要补测。未来是否安排设备验证由用户决定。当前性能基线仍按已有约14ms纯C4与约23ms热窗处理，禁止把未知差额编造成已定位的精确host占比。
