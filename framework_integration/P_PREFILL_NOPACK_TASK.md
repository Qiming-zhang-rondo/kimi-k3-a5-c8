实现commit：6b576b628032468e413d672f8bd855e6f823eb70（sfa-host-reduce-next）。本分支仅同步任务；请先取得该commit的完整源码。

# P侧大chunk NoPack：源码交付与执行入口

## 本轮修复

依据主分支37b7e0d中的P侧trace：237次`qsfa_recent128_batched_serving`平均870.22us；小T NoPack已部署，但大T仍走旧S1。该trace不足以单独解释不同并发的TTFT差值，先修源码中确认的P路径缺口。

- 新增`qsfa_recent128_batched_serving_nopack`，T>8使用原生S1调度、72B tiling、一次attention，**无外部reduce**。T<=8维持已有S4/S2 NoPack。
- 大T每个query首次搬Q时，由原生TND offset重新计算全局行，不能用固定AIC编号或请求内行号；NoPE512/RoPE64直接写入原有L1 Q tile。Q搬运无外部打包、中间GM写回或新增UB/L1缓冲；标签预取沿用已有专用UB缓存。
- 把已有批量tag/epoch预取用于新P入口；编译开关仍为`QSFA_BATCHED_PREFETCH_TAGS`。旧packed S1 baseline不变。
- 新S1最多允许32 AIC，Python只在prepare阶段读取实际`cube_core_num`，取`min(T,实际核数,库上限32)`；属性不可用时保守使用16。旧API的16上限不改。
- S1原输入/输出mask和每次输出清零保留；padding、空请求和固定地址Graph更新仍按原合同处理。
- P沿用已有每步一次的`fused_serving_routes`，明确开启原融合开关；不在每层重算路由。已增加T1024/B32、T8192/B32的实际kernel body宿主检查，包含空请求、非连续输入、valid和尾部保护。
- 完整DSACP分片直接复用预先缓存的原始路由视图，取消逐层路由copy；尾分片仍保留补齐和copy。每次Graph重放读取原存储中的新值，不缓存设备内容。
- 旧724 ABI3库可继续运行小T。若缺少新S1能力，大T明确保留packed fallback，不能把它当新P候选已验证。非ND、不满足stride/对齐、非完整64-head组也保留原路；启用外部融合pack时，其fallback现在同样覆盖大T。
- APC/PD/MTP/chunk生命周期、C4主cache和BF16热环布局不改。此项不是精度回退或GPQA掉分的已证实修复。

## 构建和能力确认

复用178已成功构建724 NoPack的同一SDK、ASC_DIR/CMAKE_PREFIX_PATH、编译器和依赖。用独立目录，不覆盖工作库，不升级/混用CANN，不启停服务。

```bash
cmake -S experimental/single_pass -B /tmp/reader-build-p-nopack \
  -DCMAKE_ASC_ARCHITECTURES=dav-3510 \
  -DSFA_SDK_ROOT="$ASCEND_HOME_PATH" \
  -DQSFA_BUILD_KV_SPLIT=ON \
  -DQSFA_BUILD_BATCHED_SERVING=ON \
  -DQSFA_BUILD_BATCHED_KV_SPLIT=ON \
  -DQSFA_BATCHED_PREFETCH_TAGS=ON \
  -DQSFA_BATCHED_REDUCE_HEAD4=ON \
  -DQSFA_BUILD_BATCHED_SEPARATE_QUERY=ON
cmake --build /tmp/reader-build-p-nopack -j8
```

ABI3/208B和原小T tiling112B继续存在。新库另外必须导出：

```text
QsfaBatchedKvSplitNoPackLargeTEnabled() = 1
QsfaBatchedServingNoPackTilingBytes() = 72
QsfaBatchedServingNoPackTagPrefetchEnabled() = 1
QsfaBatchedServingNoPackMaxAic() = 32
QsfaBatchedServingLaunchNoPack
```

Bridge配置须有`large_t_direct_query=true`、`native_tiling_bytes=72`。大T plan须报告`selected_path=batched_v4_nopack`、`reduction_launches=0`和实际AIC数；不能只检查符号存在。

## 一次完成独立门禁

一次启用本轮P侧整套可用融合，保留框架配置`single_pass_kernel=batched_kv_split4`：

```bash
export SFA_RECENT128_DIRECT_QUERY=1
export SFA_RECENT128_FUSED_ROUTES=1
export SFA_RECENT128_FUSED_QUERY_PACK=1
export SFA_RECENT128_QUERY_PACK_LAYOUT=flat
```

NoPack优先，外部融合pack仅供不满足直接读取条件的形状回退，不能两者都运行。DSACP路由视图复用无额外开关。不要切成另一条attention路线；不要关闭APC、Graph、MTP或PD来规避问题。新T/B/stride的路由和pack签名必须在Graph捕获前预热；复用原warmup流程，不在capture中第一次JIT。

先在已允许的空闲卡做现有独立数学/Graph门禁。runner新增`--require-large-t-direct-query`，可防止旧库fallback被误报成功。示例中输出目录必须全新：

```bash
SFA_RECENT128_DIRECT_QUERY=1 python experimental/single_pass/run_batched_smoke.py \
  --library-dir /tmp/reader-build-p-nopack --kernel batched_kv_split4 \
  --heads 64 --keys 4096 --graph --poison-invalid-topk \
  --require-direct-query --require-large-t-direct-query \
  --case b1_q4 --case b1_q32 --case b1_q128 --case b8_q4 \
  --output /tmp/p-nopack-first-check
```

实际local H若为128，使用`--heads 128`；不得从TP大小猜H。选中的大T须出现新kernel和零归约，固定地址Graph变更数据、qcum、valid、bank/epoch后仍过数学及fault控制。prefix=0/257沿用`--topk-prefix`做空侧/尾部控制，失败则停止性能测量并保存错误。

runner还提供b1_q16/b1_q1024/b8_q16/b8_q128显式形状，不增加默认矩阵。大chunk测试环容量自动按`128+queries-1`上取整到128，避免测试自身覆盖早期query的高精度窗口。1024行的完整CPU数学参考耗时较长，不在第一轮编译检查强制跑。

本次准备的入口已支持设备实际32 AIC。若数值或编译出现问题，先由内网agent在相同SDK下自行修复并提交最小diff/原始错误；不能悄悄回退旧16核packed路再宣告通过。必要时可明确使用16核做定位，保留两个结果。

## 通过后接回服务

只调整P对应overlay源码和`library_dir`到本轮独立构建，保持既有启动特性。D当前已验证小T路径无需因P性能检查反复重启；服务由用户手动控制。

P计划/短trace必须出现`qsfa_recent128_batched_serving_nopack`；不存在独立Q pack；无外部S4 reduce。`route_configuration`应为`fused_integer_serving_routes`；完整DSACP路由更新不应再逐层发copy kernel。新Python搭旧库仅说明fallback可用，不代表本轮优化接入。

这些改动作为同一份源码交付，不拆成多次拉取的性能候选。不要直接删除剩余mask：S1的`query_valid`当前仅限制热路由，且H128的输出where承担两组H64结果拼接；盲删会改变有效性/布局。本轮未把这两项错误称作已经融合。

同一P配置下再比TTFT/吞吐，记录T分布、chunk=1024、max_num_batched_tokens、local H、实际核数和并发。不能把c8 profile中的平均kernel耗时直接外推成c1 TTFT收益。TPOT和GPQA结果另存；不预报加速比例或精度提升。

提交源码差异、构建退出码/库SHA、能力值、首轮控制结果及实际选中入口的小JSON即可。无需再上传整套私有源码或12MB trace；已有原始文件仍保留内网。

## 交付状态

当前为源码与宿主回归完成；A5编译、设备正确性/Graph、P侧TTFT收益需由内网实际结果确认。宿主结果见`framework_integration/evidence/p_prefill_nopack_host.json`。
