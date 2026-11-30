# Recent128 APC + Store + PD 统一候选验收

本任务继续现有 `START_HERE.md` 与 `CURRENT_FRAMEWORK_TASK.md` 的运行约束。内网代理负责一次性完成启动前检查和证据整理；用户在检查通过后手动同起 P/D。不要停止现有服务、换 CANN/算子包、改驱动、改缓存布局，或者通过关闭 APC、Store、Graph、MTP、并发、chunked prefill 来获得“成功”。

本候选保留 MXFP4 主缓存和 BF16 recent128。APC 增加的是**本引擎、有限槽位、逐层配对的 BF16 快照缓存**：只有原生 C4 前缀身份与 BF16 快照都命中，且所有预期 worker 的真实复制事件都完成，才能复用该边界。没有 BF16 配对的 C4/Store 命中按 joint miss 重新计算。**未实现 BF16 在外部 Store 的跨进程/跨节点持久化**；Store 仍保留原生 C4 存取。P→D 的 BF16 sidecar 是独立且显式的 PD 传输，不等于 Store 持久化。

已实现范围：当前固定 ced/c09 路径、TP 与原有 DP 拓扑、PCP=1/DCP=1；Graph/MTP/chunked prefill/PD/APC 的代码合同已接线，但本提交没有实际 A5 服务验收。独立 compact/ABI2 设计不在本轮部署内。配置中 enable_dsa_cp 沿用已跑通路径，它不等于把 PCP/DCP 并行度改为大于1。

## 1. 启动前一次完成

沿用已经能执行正常请求的 P/D 配置、环境、CANN、vendor、库及原生 Mooncake 子项。保存当前配置、原始含 Store 的配置、已安装 overlay manifest 与工作启动命令。配置中不得包含凭据；不要上传模型/权重/完整私有框架源码。产物目录使用新路径，不覆盖已有报告。

分别用 `prepare_prefix_candidate.py` 从工作配置生成**新** P/D JSON，恢复原有 Store 子项及顺序，并启用 APC。`--prefix-slots` 按实际显存预算选择同一已审查值；不要为了通过检查盲目提高 `max_query_chunk`、内存利用率或修改调度并发。默认选择 `prefix_copy_backend=triton`，是本轮真正的单次复制候选；`torch_reference` 保留作显式对照，Triton 失败后不得自动切换它并声称候选通过。

```bash
python framework_integration/prepare_prefix_candidate.py \
  --current /实际目录/P-working.json --original /实际目录/P-original-with-store.json \
  --output /新产物目录/P-prefix.json --prefix-slots 8 --prefix-copy-backend triton
python framework_integration/prepare_prefix_candidate.py \
  --current /实际目录/D-working.json --original /实际目录/D-original-with-store.json \
  --output /新产物目录/D-prefix.json --prefix-slots 8 --prefix-copy-backend triton
```

先运行只读、标准库离线门禁。`--vllm-root` 是包含 `vllm/` 的实际源码父目录，`--va-root` 是包含 `vllm_ascend/` 的实际源码父目录，不能用另一个 checkout 替代实际 worker 的源码。P/D 源码不在同一文件系统时，在两端各自核验同一对候选配置。

```bash
python framework_integration/prefix_candidate_preflight.py \
  --vllm-root /实际/vllm-source-parent --va-root /实际/va-source-parent \
  --p-config /新产物目录/P-prefix.json --d-config /新产物目录/D-prefix.json \
  --output /新产物目录/prefix-static-preflight.json
python framework_integration/serving_preflight.py \
  --engine-json /新产物目录/P-prefix.json --output /新产物目录/P-serving-preflight
python framework_integration/serving_preflight.py \
  --engine-json /新产物目录/D-prefix.json --output /新产物目录/D-serving-preflight
```

`prefix_candidate_preflight.py` 比较 vLLM `ced6857` / VA `c09d3e2` 的 38 个相关源码 AST 合同，覆盖 scheduler 四元组、manager 三元组/截断、缓存失效、原生 legacy metadata、Multi/所有 rank 的 worker receipt 聚合、Store LoadSpec 与查询接口、MTP 最终化。源码只解析、不执行。陌生合同提前 `BLOCKED`，由代理就地审查并报告差异，不能删掉检查硬过。`STATIC_PASS` 仅表示源码合同和显式配置通过，不代表已验证 NPU、Graph、实际选路或端到端性能。

在 matching NPU 容器内执行小规模真实复制检查；确认当前卡没有其他测试/推理作业冲突。此检查不会加载模型或启动服务，只分配独立小张量；未经授权不能停止占卡作业。下面以 `max_query_chunk=1024` 对应 `ring_capacity=1152` 为例；应使用静态报告中 P/D 各自的真实 `ring_capacity`。两端不同则各测一次，不能用容量 256 的编译结果代替实际容量变体。

```bash
python framework_integration/check_prefix_capture_device.py \
  --run-npu --device npu:0 --layers 2 --capacity 1152 --slots 2 \
  --output /新产物目录/prefix-capture-device.json
```

上面的 256 只是示例。必须对 P/D 静态报告中的每个不同 `ring_capacity` 各跑一次，把 `--capacity` 改为实际值（如1152），每次用新的 output。该参数是编译常量，不能用256的通过结果代替1152变体。

必须全部 PASS：Capture及Restore的 BF16 原始位不变、真实 position/epoch tags、环形跨界、长度 1/127/128、坏 tag 被拒绝、同槽坏复制后的下一代恢复正确；随后同脚本还验证真正 PrefixWorker 的 Capture→事件回执→源bank污染/复用→Restore→新epoch，不能只看独立内核通过。任何编译/控制错误由代理在该独立检查内解决；不得静默降级、在设备异常后继续跑性能，也不得因这个检查通过就宣称服务适配完成。保留原始错误和最后成功用例。

最后按现有 installer 的检查/备份流程更新 overlay，并核对实际 worker 将加载本次 runtime。使用 `install_overlay.py --source-profile pr199`；保留原来的其余路径和模式参数，不能误用默认 legacy profile。PR199 原始源码集使用 `--source-profile pr199`，不要误用默认 `legacy`，也不能靠改 expected hash 绕过未知源码。已管理安装使用原流程的 `--update-runtime` 和外部备份目录；仅确有本地 runtime 改动且已保存证据时使用其受控替换参数。候选源码必须由当前工作 checkout 的本地副本产生，包含尚未commit的已验证修复；不能只用git worktree HEAD遗漏这些修复。副本及overlay备份留在内网，禁止上传整个私有checkout。只在这个候选副本更新已管理 overlay，启动时核对实际import路径，不手改 vendor/私有核心源码。一次性给用户返回：静态报告、复制检查结果、候选 JSON 路径、安装 manifest、两条保持原有环境的启动命令及必要的显存预算。**到这里由用户手动启动 P/D 一次**。

## 2. 同一次 P/D 进程完成验收

先确认两端实际库、模型及量化模式未改变；保存实际 connector/worker 类名、所有逻辑 rank 的层清单（含 target + MTP）、Graph/MTP 选路、APC/Store 开关和本轮 copy backend。仅有配置字段或服务端口就绪不足以证明选路。诊断保留为按需日志，不恢复每层 `.tolist()` 同步。

按顺序在同一进程完成以下矩阵；每一步记录请求哈希、实际 token 长度、官方调度起点/本步 token 数、原生 C4 命中、配对后允许边界、BF16 Capture/Restore/PD 结果，以及响应完成状态。不要上传请求原文。一次失败应保留最小 traceback 与现场，停止后续性能/精度统计，不要通过关闭特性重启另一个“候选”。

| 场景 | 检查要点 |
| --- | --- |
| 冷请求、短 prompt | 首次无 APC 时从 0 创建；短 prompt 仍走真实 PD 完成协议，D 首读前 BF16 就绪。 |
| 完全相同 prompt 重复 | 原生 C4 命中且 BF16 配对 READY 才能复用；每个 worker 完成 restore 后再允许该边界首读。 |
| 公共前缀、不同后缀 | 命中实际共享 hash/边界，不能因 request ID 或相同长度误配到另一后缀。 |
| 非整块/不足 128 的边界 | 原生块对齐和 prefix identity 决定命中；无配对时 joint miss，不能等待 worker 非零 NEW 后才报错。 |
| BF16 槽位淘汰 | 顺序完成多于 prefix slots 的不同可缓存前缀，再回访最早前缀；在途 capture/restore 不得被覆盖，已淘汰前缀应正确 miss。 |
| 原生 C4 块回收/重新使用 | 旧配对身份失效，物理 block 或 request bank 复用不能带入旧 epoch 的 BF16。 |
| Store 原生命中 | 无本地 BF16 配对的外部 C4 命中必须 joint miss；有配对时只放行匹配边界。Store 配置、保存和正常完成链仍启用。 |
| chunked prefill | 用超过实际单步预算的 prompt 产生至少两步，覆盖第二 chunk 非零起点、边界附近窗口及同请求连续 lease；不得把续算误判为新 APC 请求。 |
| 并发 1/2/4/8 | 在已配置调度容量内逐档请求，混合冷/热/共同前缀；bank/epoch、PD arena 和 prefix 槽位互不覆盖。 |
| Graph + MTP | 保持工作配置；核对真实 Graph replay 与 MTP 调用。Capture/restore 生命周期复制在图外，事件顺序涵盖 target 和 draft，投机候选未决不能发布有效快照。 |
| APC + PD 重叠 | 异步 PD 接管 BF16 时不重复导入 APC；若原生存在零 external 且同帧调度路径，精确 prefix restore 与 PD ACK 去重都须有证据。未实际出现该原生分支写“未触发”，不能冒称已设备覆盖。 |

通过现有真实 worker `collective_rpc(validate_worker_serving)` 取得 `prefixes`：所有rank的 layer_manifest 必须完整，counters.capture_ready/restore_complete 必须实际增长，failures必须为0；不能用一个新建Python进程读取服务状态。异步Capture尚未回执时，下一次请求可能仍正常joint miss；有READY回执后必须再证明真正paired hit。槽位只有8个不是并发限制：无空闲Capture槽时跳过缓存，仍正常完成请求。

不要用响应耗时下降代替 APC 命中证据，也不要用所有请求都 miss 的运行冒充 APC 验收成功。若 Store 中只有 C4，进程重启后缺本地 BF16 快照而发生 joint miss 是当前合同；它不能被描述为跨节点 BF16 Store 缓存已支持。

## 3. 功能通过后再收性能与精度

保持同一次 P/D 的有效配置，使用用户既定 `bench_tpot.py` 的请求数量/长度/输出长度及并发口径收集 TTFT、TPOT、吞吐和容量；记录所有开关、实际编译/Graph状态与是否占卡干扰。候选性能必须与同构建、同配置口径的有效基线比较，不能把不同批次 microbench 的数值拼成收益。不承诺零开销或吞吐提升。

GPQA 使用用户已有评测配置及固定数据/采样设置，记录完整分数和样本数。单算子相对 L2 不能代替模型分数；本轮不顺手把 `scale_alg=2/dst_type_max=7` 等曾发生端到端退化的独立调参混入候选。

最终只推送小型证据：commit/manifest、两端 source fingerprint、候选配置的去敏开关、复制检查 JSON、功能矩阵 PASS/FAIL/未触发、必要 traceback、统计摘要。不要上传大体积 dump、完整私有源码、模型或权重。明确分开“代码已实现”“宿主检查通过”“设备验证通过”“服务功能通过”“性能/GPQA已测”，不把前一项当作后一项。
