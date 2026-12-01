# 独立性能候选：先明确Graph分支，再验batched KV-split

本分支是性能候选，不是已验证性能发布。主分支c53736b先解决P侧controller；本任务不得与那次热修混装。保留当前服务/库/配置，不自动启停服务，不换CANN/vendor，不关闭APC、MTP或Graph。所有A5阶段由内网agent执行，宿主测试不能替代。

## 已确认的接入差距

独立B1 KV-split S4曾测到W128约50.48us，而原V4约81.99us；此历史prepared-read不是当前服务耗时。框架的旧`batched_v4`并没有接这个split入口：T1仅1AIC，T4仅4AIC，无KV分片。新候选增加真正batched TND的split调度，保留每请求bank/epoch、空行fault合同。

`batched_kv_split4`表示最大S4策略，按**实际padding后的总行数T**选择：T1–4用S4（T4=16AIC），T5–8用S2，T>8或物理cold pool不足2048时明确走原batched_v4。不是“split16”。大prefill仍走原reader，本候选不能许诺解决P侧TTFT差距。

每组仍计算64heads；真实local heads不足64会padding，超过64分多组。TP8不能推导local heads=总heads/8：DSACP可能恢复full heads/token shard。必须采实际impl/local_num_heads和group数。

## A. 已运行服务的有界Graph分支检查

先用`collect_decode_state.collect_live_decode_state`的现有workerRPC入口采实际target/draft类、draft_use_cuda_graph、glm_draft_graph_supported、reader_geometries、库SHA和有效Q/budget/slots。不要新建LLM进程。

要观察真正分支，stage `framework_integration/live_aclgraph_probe.py`到当前RPC可加载的位置，复用项目已用worker callback传输机制，调用：

1. `install_live_aclgraph_probe(worker,max_calls=32)`；
2. 用少量正常请求触发目标/draft调用；
3. `collect_stop_live_aclgraph_probe(worker)` 取结果并确保卸载。

此模块的状态挂在真实worker上，RPC重新按绝对路径加载也可取回。最多64次选定wrapper调用后自动恢复原方法，不使用定时器。未知/Breakable或字节码不同返回UNSUPPORTED，不能硬改校验通过。不要开启新的公共管理端口；现有RPC不可用则明确缺项，不为探针重启服务。

探针不加Tensor操作、设备同步、逐层日志或计时；它只是短期host分类，其间请求不能用于性能统计。结果区分eager/capture/replay与FULL/PIECEWISE，不能把PIECEWISE叫attention FULL，也不把host FULL分支当成已检查设备图里每个任务。若要直接证明reader任务在图中，仍取匹配的设备轨迹。

特别核对MTP：匹配c09源码中GLM drafter默认`_glm_draft_graph_supported=False`时强制draft eager，target Graph保持原设置；实际插件可能覆盖这个flag。不能据`FULL_DECODE_ONLY`声称两者都Graph，更不能把官方draft eager叫本reader回退。

## B. 不加载模型的独立构建与控制

使用新build目录，复制既有成功构建的匹配SDK/ASC编译器参数；不覆写当前.so。确认`CMAKE_ASC_ARCHITECTURES=dav-3510`，显式启用：

```text
QSFA_BUILD_BATCHED_SERVING=ON
QSFA_BUILD_KV_SPLIT=ON
QSFA_BUILD_BATCHED_KV_SPLIT=ON
```

新导出`QsfaBatchedKvSplitAbiVersion=2`、`BuffersBytes=160`、`TilingBytes=112`；原ABI1和entry保留。新bridge是独立源文件，旧reader不会要求新符号。不要把旧B1 split的tiling/入口拿来直接解释batched数据。

令下面的library-dir和source-root指向真实候选构建/本分支，heads填A阶段实际rank-local值。产物必须用新目录：

```bash
python experimental/single_pass/run_batched_smoke.py \
  --library-dir /实际/新候选build --source-root /实际/本分支checkout \
  --kernel batched_kv_split4 --heads 64 --keys 8192 --graph --benchmark \
  --output /新目录/batched-split-full
python experimental/single_pass/run_batched_smoke.py \
  --library-dir /实际/新候选build --source-root /实际/本分支checkout \
  --kernel batched_kv_split4 --heads 64 --keys 8192 --graph --topk-prefix 257 \
  --case b2_q2 --case b2_q4 --output /新目录/batched-split-prefix257
python experimental/single_pass/run_batched_smoke.py \
  --library-dir /实际/新候选build --source-root /实际/本分支checkout \
  --kernel batched_kv_split4 --heads 64 --keys 8192 --graph --topk-prefix 0 \
  --case b2_q2 --case b2_q4 --output /新目录/batched-split-empty
```

默认新候选矩阵含B1Q1/B1Q4/B2Q1/B2Q2/B2Q4/B8Q4：覆盖S4、S2、多请求、零长度请求/padding和大T原路径。独立FP64数学参考必须通过，phase0→phase1改变qcum/valid/分页/epoch后Graph仍正确，坏epoch必须latch且不因修复输入自动清除。前缀257/0让部分split或全部split真正为空，不能只拿padding代替。

`--benchmark`仅在数学/故障控制通过后与旧batched_v4做10轮AB/BA，测**完整reader**（含query/RoPE打包、TopK mask、输出处理），报告真实T/S/AIC及每轮比值。它不是服务TPOT，也不包含producer/QLI。不要拿这个新完整路径数据直接与历史prepared50us比较。出现编译/数值/设备故障停止后续性能，保留原始小错误；不要重置业务卡或切换算子包硬过。

## C. 独立设备通过后才准备服务候选

从当前已验证ON配置深复制，仅选择新`single_pass_kernel=batched_kv_split4`、独立source_root/library_dir，并更新到本分支Python runtime。保留原ON作为回退。先跑serving_preflight的host能力检查，旧库缺新符号必须在加载权重前失败。内网agent只准备候选、说明差异和启动命令；由用户手动启动。

同构建同配置A/B保留P/D原生Graph/MTP/QLI/量化及真实cache状态。增加的两项Python候选优化是：无待决prefix任务时空decode不再扫描80层/16槽；同routing lane、同stream、明确非capture且bank/epoch表完全相同才省重复H2D，未知/capture/dummy/换stream保持原路径。位置/valid仍逐步更新，不能从这些宿主省操作测试宣称TPOT已恢复。

先确认APC/PD最小功能和真实Graph分支，再按matched任务收TTFT/ITL/吞吐及MTP接受率。报告实际加载commit/库SHA；c4b399的ON10:27产物早于11:12 slots16变更，不能混成同一运行身份。本轮不混scale_alg=2/max7或其他量化参数。

只提交小JSON/CSV、控制结果/ABI/真实形状/完整reader配对表/必要traceback；不要上传私有源码或大trace。只有A5和服务数据回来后才能说收益是否成立。
