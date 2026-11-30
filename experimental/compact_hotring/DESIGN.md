# Compact HotRing 候选合同

状态：隔离设计；未接入运行框架，ABI2 未编译、未在 A5 验证。当前已安装的算子、启动入口和 P/D 任务保持原样。

目标是把持久高精度状态的大小与大 prefill chunk 解耦，保留原 MXFP4 packed400 主缓存、原 TopK、BF16 latent512/RoPE64 和 recent128 语义。不将“P 能连续跑14个 chunk”视作混合精度正确性、P→D成功或模型精度通过。

## 1. 选择：已提交 H128，另设有界 S 行候选区

设 W=128，S 是**实际验证阶段每请求最大 Query 行宽**，包含真实输入行及 MTP 候选，不是仅 draft token 个数。当前 draft=3 时 S=4。

主方案使用两种独立的固定存储，不是两份完整历史快照，也不是按大 prefill Q 分配的持久 ring：

- 已提交 BF16 历史为 `[P,128,...]`，以 `logical_position % 128` 定位。
- MTP 候选为独立 `[P,S,...]`，以本次验证的 request-local ordinal 定位。
- 两者都有真实position/epoch tags；候选区不能冒充已提交历史。

当前step attention期间，历史完全冻结；只有真正接受/已物化边界授权后才更新。独立候选区避免了旧大ring所需的 `W+Q−1` 保留约束。

MTP 候选即使重算已有逻辑位置，也写入独立候选区；拒绝不会破坏该位置旧的已提交版本。因此这里不依赖“候选只在已提交末尾追加”的隐藏假设。

可选实现可把历史与候选放在 `align128(W+S)=256` 的物理bank不同段中，但这只是存储对齐选择，不是BF16 reader或新ABI2的必要要求，会浪费当前S=4时的124行。旧reader-only模环下界 `align128(W+S−1)` 也不能代替独立版本存储；它无法保证同逻辑位置的tentative重写可回滚，某些S边界还会丢失严格PD/APC快照需要的第128条旧记录。

## 2. 当前 step 使用独立的全局 BF16 工作区

每个明确的执行 lane 预分配：

- `step_kv: BF16[N_capacity,576]`，前512列 latent、后64列 post-RoPE；原始 pre-MXFP4 数值。
- 全局行的 `position:int64`、`request_bank:int32`、`request_epoch:int64`、`valid:bool`；可引用已有固定设备路由，不能为每层做 CPU 提取。
- 全局 request 的 `query_start_loc:int32[B_global+1]`。
- local reader request 到全局 request 的显式映射；没有 CP 的路径可用固定 identity 映射。

`N_capacity` 必须覆盖真实全局 padded batch bucket，并向 TP 对齐；不是 `P × 最大单请求Q`。例如调度总预算32000、TP8时，实际 global bucket32000就分配32000行；若真实 Graph bucket更大，必须按那个 bucket 单独预算，不能用32000掩盖溢出。

同一层的 Native/Prolog 原始 BF16 producer 写工作区，原 MXFP4 量化和 C4 store照旧。已有 DSACP gathered `[N_pad,576]` 可作为合适的源/目标，只有真实 stride/layout满足合同才能直接复用。不能从 C4 反量化造 BF16。

隔离ABI2 attention最小新增合同是当前step KV及上述全局路由指针、global N/B容量、固定row-stride576和local→global request映射；已提交历史改为固定 `[P,128,512/64]` 及对应tags。保留原query/cold/TopK/block-table/local-lengths/request-bank/epoch/valid/fault输入语义。候选区由独立stage/accepted-commit入口管理，不要求attention直接读取候选地址。descriptor的实际顺序/字节数须在新头文件、桥接与device源码共同定义并检查，不能猜测旧tiling或将ABI2结构传给ABI1入口。

## 3. C4 与 hot source 的精确选择

仍遍历原 TopK 中的 logical token `k`，当前 Query 的 corrected device position为 `q`：

1. `k<max(0,q−127)` 或 `k>q`：按原有效/因果规则处理；合法旧 token走原 C4 路径。
2. `k` 位于最近128内，且属于该 request 当前 step 的有效全局行区间：从 `step_kv` 读取。
3. `k` 位于最近128内、但早于当前 step：从已提交历史段读取。

对当前 request，令全局行区间为 `[a,b)`，设备首行位置为 `p0`，候选行 `r=a+(k−p0)`。只有在已验证该请求本step有效位置为连续前缀时才允许这种 O(1) 映射，并要求：

`a<=r<b && step_valid[r] && position[r]==k && bank[r]==request_bank && epoch[r]==request_epoch`。

当前位置落入本step却缺行、tag不符或发现非连续位置，必须报 sticky fault；不能退回旧历史中的同位置数据，也不能静默退C4。若实际模型路径需要非连续位置，应增加显式设备映射并单独验证，而不是猜算式。

历史槽为 `bank*128 + (k % 128)`，要求 position/epoch 精确匹配。独立候选区只供提交kernel读取。原 TopK不排序、不补全、不强制加入全部128个近期token。

## 4. CP：写入全局，读取局部，不能互换索引

DSACP Native原始tap可能仅有本rank连续token片段，必须按真实TP token次序得到全局step KV。原C4 packed gather与布局不改。所有TP rank参加同一BF16 collective序列，不能按valid或是否本rank有query决定参加。

reader的Query数可为 `N_pad/TP`，但step KV索引始终在全局行空间。`boIdx` 若对应局部request表，必须经过显式local→global request映射才能查全局query_start_loc。不能用local Query行号、local CPU start或`global_Q/TP`重建历史。

Graph padding、空尾rank与actual token数量由设备valid过滤。所有跨rank行序、dtype、stride、tag和epoch都属于ABI合同，不仅是shape相同。

## 5. 写入与提交顺序

### Prefill与普通连续chunk

本层先生产当前step BF16，再算本层整个chunk的attention；完成后，仅将每请求最新最多128条已物化、已提交KV写入历史段。旧历史在本层reader全部消费之前不能覆盖。

普通下一个chunk继承该request的bank/epoch，不重新导入、不清空历史。新chunk可在整个全局预算内变化，持久H128与S候选区均不随prefill Q扩大。仍要预算reader自己的Query scratch及原框架内存，不能据此任意增大调度预算。

### MTP验证、接受与拒绝

验证时attention读取旧已提交历史＋当前step；本层reader完成后，把最多S条候选拷入该层独立候选区，随后全局step工作区才可复用。候选区在接受决策前持续保留，不随下一个layer覆盖。

框架提供真实**设备端已接受且KV已物化的边界**后，提交kernel把获准候选行更新到历史段，并使下一step依赖提交完成事件；此后清除本次所有候选有效性。拒绝行不发布为历史；完整拒绝保持旧历史版本。纠正后的GPU位置、valid和实际物化边界是权威来源。

不能用CPU乐观start、scheduled token数、模型forward返回、accepted output个数或固定`+1`代替此边界；新采样bonus token可能尚无KV。target与draft各层需各自真实有效的候选/提交合同，不用一个推测的CPU计数统一推进。

位置回退到真正已提交边界之前属于恢复/回滚事件，走显式恢复合同；不能由普通MTP提交自动覆盖。原框架缺少设备接受接线时，此候选仍未适配完成，不能关闭MTP换通过。

## 6. 工作区复用必须有实际所有权

省内存的前提是工作区按**执行lane的真实存活期**复用，不是创建80个layer各一份N工作区。每次使用的顺序必须为：

`取得固定slot → producer/CP完成 → reader完成 → 历史更新或候选暂存完成 → 释放slot事件`。

下一使用者等待真实设备事件，不做每层host synchronize。通信流预取、target/draft、ubatch或独立前向若可能重叠，必须使用不同slot，或有经过验证的事件依赖。不能暗中假设所有层/所有stream天然串行；增加等待或slot数都要纳入配对性能和内存测量。

Graph warmup/capture之前固定slot、路由视图和候选区；replay不分配、不构造plan、不做`.item()`/`.tolist()`。同一request的下一step不能先于上一step获准提交；不同并行执行不能共享尚存活的slot。slot数是有界资源，容量不足需背压，不能覆盖、无界分配或杀worker。

## 7. APC与P/D的入口和出口

APC/PD在真实恢复边界h导入原始BF16 `[max(0,h−128),h)`，写入新布局的已提交段，重绑本地bank/epoch；候选区初始无效。主C4到达不等于BF16到达。APC使用同一prefix身份、模型/精度配置及真实h配对，BF16 sidecar有界、受引用与C4淘汰联动保护。

源端只有在各层已获准提交、拷贝完成后，才能导出该边界的归一化last128快照。原PD wire payload的BF16/tags形状可保持不变，但ABI2内部导出必须使用新历史段地址；不能复用旧`position % capacity`代码。

真实APC命中但无配对BF16时，缩短本请求联合命中边界到已有配对点并重算后缀；没有配对点则本请求从0重算。不得只多退一个Block后宣称数值一致，因为第一个重算Query仍需要更早历史。普通连续chunk不走此回退。

源request bank释放、源arena订阅/ACK、D首读准入继续沿PD独立生命周期；不因工作区复用就提前回收仍可能被远程读取的快照。新设计不替代现有PD背压/多读者ACK，也不绕过APC或MTP未完成的接线。

## 8. 数值内存例子：P32、N32000、80个本rank层

每token每层高精度存储：`512*2 +64*2 +8 +8 =1168 B`，含position/epoch tags。以下均为每NPU，假设这些层的latent/rope在TP rank复制；TP8总量另乘8。

| 项目 | 每NPU |
| --- | ---: |
| 现行Q1024：P32×C1152×80×1168 | 3285MiB（3.208008GiB） |
| 新已提交H128持久历史（含tags） | 365MiB |
| 新独立S4候选区（80层，含tags） | 11.40625MiB |
| 一个全局BF16 `[32000,576]` 工作区 | 35.15625MiB |
| TP8本rank额外pack `[4000,576]`（如需要） | 4.39453125MiB |
| 新历史＋候选＋一个全局工作区 | 411.5625MiB（0.401917GiB） |
| 若每层都保留一个全局工作区 | 3188.90625MiB，只比现行ring少约3% |

表中不含既有C4主缓存、query/output scratch、路由、额外同时存活lane、allocator保留、其他模型内存及PD arena。现P32/80层last128 PD arena backing约368MiB，仍独立存在，不因这里的压缩消失。不能把表中局部节省直接当作服务可用HBM或吞吐提升。

## 9. 实现与准入顺序

1. 新建独立ABI2 descriptor/exports和size/version检查；ABI1保留，不改变原160B入口。
2. Native current-step producer、CP全局映射、reader双来源选择、prefill尾提交及MTP候选/接受提交一起形成闭环。Prolog需真实新variant输出当前step BF16；不能只改Python函数名/marker。
3. 隔离宿主数学/生命周期测试，覆盖current/history边界、跨128/256回绕、全空/尾padding、重排、APC真实h、完整/部分拒绝、同位置重算、PD多读者与候选未提交导出拒绝。
4. 匹配实际CANN/AscendC编译ABI2；先A5小矩阵，再同一真实activation/TopK对照ABI1。记录sticky faults、有限值、原C4字节/TopK不变及accepted历史覆盖。
5. Graph/MTP/CP/真实P→D/APC组合和所有实际bucket通过后才评估接入。性能使用同轮配对完整scope，记录工作区slot数、同步/事件、峰值HBM与cache blocks；不预报加速倍数。

当前阶段仍是设计与隔离候选实现；没有“已接入”“已编译”“设备正确”或“无性能损失”的结论。
