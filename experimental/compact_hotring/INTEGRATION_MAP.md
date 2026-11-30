# 紧凑历史与共享 step KV：集成映射

状态：独立设计与宿主参考实现阶段。本文没有修改运行中的 overlay、V4 二进制、私有 Prolog 或内网执行任务；没有新增 A5 正确性、Graph、PD 或性能结果。支持边界仍是已审阅的 D512/R64、packed400，不包含 NoPE272。

## 1. 内存目标与语义

`max_num_batched_tokens=T` 是一次调度的全局 token 预算：`sum(Q_i) <= T`，不是每个请求各有 T 个当前 token。现有 `ServingState.register_layer()` 为每层分配 `[P,C]`，`C=align128(128+max_query_chunk-1)`；若 P32、T32000、80 层，直接把 per-request Q 配成32000，会分配约89.47 GiB历史环。

目标布局分开保存：

- 每层、每个稳定请求 bank 的小历史 `[P,H,512/64]` 及真实 position/epoch tags。H至少覆盖128窗口；MTP还必须保留真实尚未决议的回滚跨度，不能默认H128已经足够。
- 每条明确串行的执行 lane 的共享当前 step KV，容量按全局T及必要TP padding，按本次实际请求切片寻址。各层顺序使用同一 workspace，不能再为每层保留一份长Q副本。
- 当前 query、TopK、原C4及其scale保持原合同。历史与当前step之间切换的是地址选择，不是量化方式、窗口定义或注意力公式。

BF16 latent/RoPE加两个INT64 tags合计1168 B/行。P32、80层、H128历史约365 MiB；T32000的当前BF16 KV payload约35.16 MiB/执行lane，另计路由、tags、TP padding和回滚保留。这里不包含query/output、原模型activation、reader plans及PD注册arena，不能当作完整服务显存预测。

一个兼容现有V4的中间方案是跨层共享均匀 `[P,C]` working ring，恢复历史后仍写整chunk再读；它去掉层数乘数，但保留P×最坏Q的工作区。真正按全局T缩放的方案需要下面的新hot地址选择合同。

## 2. 可复用的实际BF16来源

| 实际路径 | 已有文件与函数 | 可复用内容 | 仍需实现或证明 |
| --- | --- | --- | --- |
| Native，非DSACP | `framework_integration/install_overlay.py::patch_source()`；`sfa_recent128/hooks.py::capture_native_kv()`；`native_cp.py::NativeCaptureScope/capture_native()` | tap保存真实post-RMSNorm latent和post-RoPE key的张量引用。`gather_native_rows()`在TP-token-sharding不存在时直接返回这些引用。紧凑reader可以直接消费它们，避免再复制整个Q到长环。 | 不能拿query输出冒充K。核对真实行/列stride、源storage直到reader与历史commit完成的生命周期；Graph地址必须在warmup确定，跨stream要显式事件和allocator recordStream。 |
| Native + plain DSACP | `native_runtime.py::NativeProducer.write()`；`native_cp.py::NativeCPBuffers.prepare()/gather_native_rows()` | 当前方案已经额外all-gather真正BF16。gather结果是 `[TP-padded global tokens,576]`，latent/RoPE列视图行stride为576。可直接把这一结果作为共享step KV，不必再scatter整Q到每层长环。 | 原框架已有的gather传的是packed C4，不能代替BF16。现有BF16 collective仍需保留；每个TP rank必须按相同顺序参与，padding由device valid约束。 |
| PrologV3 | `serving_prolog.py::prolog_scope()/install_prolog_route()`；`prolog_provider.py::call_prolog_with_ring()`；`experimental/prolog_ring_smoke/prolog_ring_write_device.h` | inline helper在同一次真实Prolog Vector launch里，将真实FP32 quant-input用BF16_RNE写GM，并写真实post-RoPE KR。可把目的地址改为共享step KV，避免长期per-layer Q环。 | 现有provider只保留原5项query返回，没有可复用的完整BF16 K返回。K可能仅在该launch的UB存在；另一个kernel不能读取该UB。需要真实provider新增版本化step-output合同，并在原launch内side-write。不能给旧函数贴ABI标记，也不能伪造私有tiling。 |

Native的引用复用只说明可以省掉独立长Q scatter；不是所有路径都零拷贝。DSACP仍需要BF16通信；Prolog仍需要一次UB到共享GM的真实side-write。保留原QLI、Hadamard、clip、量化参数及原五项返回，不能重新计算近似K或从C4反量化补历史。

当前可审阅的inline来源是 `prolog_ring_write_device.h::Writer::{Init,ResolveRow,WriteLatentSlice,WriteRopeSlice,PublishTags,Release}`。它目前按 `bank*C+position%C` 写环，**尚未实现**紧凑step地址。`PROLOG_INLINE_INTEGRATION.md`约束仍适用：保留混合AIC/AIV task，所有helper引用置于实际Vector guard，SplitN按真实列片写完整行，一个tag owner；等待整个producer kernel完成后才能读。

## 3. 核心所有权与选择规则

稳定所有权继续使用 `scheduler_lifecycle.observe_scheduler_step()` 和 `ServingState.acquire_request()` 的真实scheduler ID、bank、epoch；不引入hash槽。请求在本step中的行号仅用于定位当前chunk，不能替代长期bank。P/D的pool大小、物理slot和epoch可以不同。

对请求r的查询逻辑位置q、其选中key位置k：

1. 保留现有causal/window判定，hot仅包含 `max(0,q-127) <= k <= q`。
2. 若k属于本step该请求的当前chunk，使用该请求的全局step起始行加逻辑位置偏移定位真实BF16 K。必须核对该行的实际position、bank、epoch、valid；不能让另一个请求或TP padding命中。
3. 否则读取该层持久历史 `bank*H + k%H`，要求position与epoch均匹配。
4. 窗内缺失仍必须latch sticky fault，不能把C4回退当作正确BF16命中。窗外保持原C4地址与原selected TopK ID。

当前chunk的全局起始行可来自权威device query boundaries；起始逻辑位置应来自同次构建的corrected device positions。异步MTP的CPU optimistic长度不能作为实际accepted边界。DSACP的query是本TP shard，而当前BF16 K是global gather；必须分别保存local-query routing与global-step K routing，不能把local query行直接当global K行。

历史不能在本层reader读完之前被本step末尾覆盖。先保持旧历史完整、读取当前chunk与旧历史，再提交最后H行。MTP需要在真实accepted边界提交，或保留足够的未决回滚历史；单纯提交“最后写入的128行”会丢失拒绝draft后所需的旧历史。全部Q先写进128环再启动首个query仍然错误。

## 4. 公共文件与准确修改点

| 文件/函数 | 当前行为 | 紧凑候选所需变化 |
| --- | --- | --- |
| `serving_state.py::register_layer/_make_binding/bind_step` | 每层保存完整 `[P,C]`；RingBinding直接指向该层环；device routes按请求bank绑定。 | 历史改为 `[P,H]`。新增独立CompactBinding或等效明确类型，区分history与step；保持scheduler admission、epoch、valid和reorder语义。不要把小历史张量塞进仍要求C的ABI1 RingBinding。 |
| `serving_state.py::export_tail/import_tail` | 按各自capacity导出/导入真实last128逻辑行，接收端重绑本地epoch。 | 指向持久history并按H取模；导出前等待history commit事件。继续compact last128传输，不拷贝共享step workspace或P物理slot。 |
| `native_runtime.py::NativeProducer.write/reader_binding/_NativePlan` | 每层plan保留CP buffers、writer和binding，整Qscatter到长环。 | 把step KV生产/引用交给lane-owned workspace；reader得到该次全局KV与路由；仅对历史保留范围做commit。plan持有正确workspace reservation，不能因 `_plans` cache继续隐式保留每层大gather结果。 |
| `native_cp.py::NativeCPBuffers.prepare/gather_native_rows/NativeQueryRoutes` | 每层/静态bucket有local+globalBF16 buffers；local-query路由切片独立。 | 将可串行的local/gather storage集中到明确lane，按layout和padding准备固定视图。保持TP group、collective次数/顺序及本地query offset；compact K的全局行合同要另列。 |
| `native_writer.py::PreparedNativeWriter` | 固定RingBinding身份与C，Triton按 `bank*C+position%C` scatter。 | 不能仅修改C或移除保护。Native TP1优先直接借用真实源；需要pack/gather时写共享step；新增history commit路径。旧writer保持原行为，候选使用独立类/版本。 |
| `serving_runtime.py::ServingRuntime.prolog_scope/native_write/read` | 选Native/Prolog，生产后调用V4；reader按既有lane reservation共享部分scratch。 | 在同层reader前绑定该step KV，reader后提交history，再发布workspace可复用事件。保持原producer route选择。 |
| `serving_prolog.py`与`prolog_provider.py` | provider ABI1只接受ring关键词，验证C保护chunk，返回原5项。 | 增加显式的新provider/binding合同；旧ABI1、原OFF路径和原返回对象不变。新版真实UB helper把GM目的地址指向共享step。私有host/tiling参数需由实际匹配源码确认，本文不定义或猜测其二进制布局。 |
| `serving_reader.py::ServingReader.prepare/read` | Python合并query，C++计划消费 `[P,C]` hot/rope/tags；`_PLANS`按lane/bucket等缓存。 | 新计划显式接收history、step KV与路由。校验全局step容量T而不是P×T；维护storage寿命/recordStream；Graph中仅更新device内容，不创建或替换plan。原V4计划保留。 |
| `experimental/single_pass/batched_serving_api.h`、`batched_serving_bridge.cpp::Prepared::Run`、`batched_serving_wrapper.asc` | serving ABI1/160B；调用InitRecentHot和InitServingBatch；只认识一组均匀ring地址。 | 紧凑方案需独立、版本化的descriptor与kernel entry。不得增添字段后继续报告ABI1/160B或把新descriptor传给原entry；旧C4/softmax/Cube合同保持。 |
| `experimental/single_pass/arch35/kv_quant_sparse_flash_attention_kernel_mla.h::InitRecentHot/InitServingBatch` | 将现有ring与bank/epoch路由交给Vector service。 | 新entry把两种hot来源及各自row/stride/route交给Vector；不改原Init参数顺序和tiling解释。 |
| `experimental/single_pass/arch35/kv_quant_sparse_flash_attention_service_vector_mla.h::ResolveRecentHotSlot/ReadRecentHotRows` | 解析 `bank*C+k%C`，随后直接从latent/rope环加载。 | 引入明确的history/step来源及源row结果，分别选择基址/stride，保留当前hotmask、精度路径、MTE事件与sticky fault。不要把新来源编码成会被旧 `slot*512/64` 误解的slot值。 |
| `pd_worker.py`、`pd_mooncake.py`、`pd_tail.py`、`pd_send_progress.py` | 导出与传送真实compact tail，独立arena注册与native/reader ACK生命周期。 | 仅调整history来源与commit完成依赖。保留本地地址优先的READ合同、P/D独立槽位、真实import和所有native/sidecar释放条件；PD回归不能被本重设计的host通过替代。 |

## 5. 固定地址、跨层共享与Graph

`NativeProducer`使用binding对象身份作为plan key，`PreparedNativeWriter`要求指针对象不变；现有reader桥也记录stream寿命。候选必须在warmup/profile前建立固定history、step workspace、route和commit计划，再capture；不能每层重绑Python张量对象，也不能首个真实请求才分配预算外大缓存。

共享的范围是明确串行的执行reservation，参照 `serving_reader.py::ServingExecutionLane` 和 `serving_runtime.py::_readers_by_lane`。它不是“同一个stream名字”或Python锁。target、draft、ubatch或重叠forward需要独立workspace，或GPU事件串行化：acquire → producer/gather完成 → reader完成 → history commit完成 → release。所有仍在读源指针的异步操作都在release前完成；不在forward里用`.cpu()`、`.item()`或host synchronize。

不要单纯把所有层的RingBinding都指向一个未经恢复的旧ring：另一个层的bank/position/epoch可能完全相同，旧tags会造成伪命中。均匀working-ring中间方案必须先清除活动scratch tags再恢复当前层历史；直接双来源compact方案则始终选择当前层持久history，且共享step每次有明确producer generation/valid覆盖。

## 6. 宿主证明与设备集成的分界

同目录参考代码应证明：全局预算分配、不均匀Q、多请求重排、chunk与环回绕、首query保护、epoch复用、MTP接受/拒绝、共享workspace生命周期、PD逻辑tail导出/异地import；它不证明AscendC、PrologUB布局、HCCL、Graph或吞吐。

设备阶段必须按真实匹配源码增加隔离entry，核对新descriptor大小/字段偏移、编译器实际arch与Vector/Cube guard，再比较原query/C4/scale和候选结果；覆盖Native TP1、plain DSACP、实际可用的Prolog路径，覆盖P32/globalT32000以及单长请求/多短请求混合。之后才做Graph动态输入、真实PD READ/import/ACK/释放/第二请求，以及同轮配对内存和性能。不能因为P完成14个chunk或宿主selector正确，就声称精度不变或A5 PD回归已完成。

审阅版本依据：`framework_integration/evidence/pr199_source_contract.json`记录的vLLM `ced6857afa0ea7b2e3f0846a62e1394e90f15607`、VA `c09d3e20b9c45c80b34ae3781440d90904a44023`；Native tap的安装点由当前`install_overlay.py`原文件SHA/AST门禁限定。本文引用公开helper和本仓库适配器，不把smoke writer当作真实Prolog实现。
