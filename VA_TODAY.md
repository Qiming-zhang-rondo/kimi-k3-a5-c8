# GLM Recent-128 在 VA 上的首次实测

**先看 T 和实际缓存格式。** 这次只替换小 T 的 BF16 读取调度，沿用同一份权重、MXFP4 写入和 BF16 热环。T 是 padding 后整个批次的查询行数，和单个请求 Q、并发数都可能不同。先让单并发解码命中优化，再测高并发回退占比。

| 运行时条件 | 应看到的路径 |
|---|---|
| 冷池至少 2048 个槽，T 为 1 到 4，满足 NoPack 条件 | S4，候选 `qsfa_recent128_batched_kv_split_attention_nopack_b_reader` 加 FP32 归并 |
| 同样格式，T 为 5 到 8 | S2，同一个候选符号加归并 |
| T 大于 8 的大批解码或大块 P | 沿用 S1，常见入口为 `qsfa_recent128_batched_serving_nopack`，无外部归并 |
| 未满足布局、头数、物理格式等要求 | 记录原路径及 fallback reason，禁止将它记成候选命中 |

[单算子结果](https://github.com/Qiming-zhang-rondo/kimi-k3-a5-c8/blob/251a4da/evidence/eaa8597_btask_results.json)的 60.3 → 50.2 µs 属于 K4096、R64、128 命中的固定 B1Q4 **Bfull 写入加读取流水**。它固定单 bank 和四行写槽，另有私有流打包 C4。VA 需保留多请求、回绕、epoch、原写入完成时序与跨机传输。当前只移植 [BF16 热行搬运及冷行解码重叠](experimental/single_pass/arch35/kv_quant_sparse_flash_attention_service_vector_mla.h)，服务加速幅度未知。不要把双流或 HCCL 收益计入本轮。

## 1　核对真实入口

从仓库根目录运行。使用已分配的独立测试卡和个人副本，先检查 `npu-smi info`。仅在自己的隔离进程内设置环境变量。下列变量均取自内网实际部署。测试目录必须是工作区之外的私有新目录。

```bash
set -euo pipefail
npu-smi info
F=framework_integration
V=$F/va_today.py
RUN=$(mktemp -d)
OUT="$RUN/build"
python "$V" inspect
# 启动器有自己的导入路径时显式传入包含包目录的检出根目录
python "$V" inspect --va-root "$VA_ROOT" --mxllm-root "$MX_TEST" --engine-json "$D_ENGINE" > "$RUN/hooks.json"
```

检查实际 worker 使用的文件路径与扫描到的路径一致。若无法访问某个仓库，在实际加载路径下找等价代码，不要仅看包版本号。记录下表实际文件行号及参数。

| 适配点 | 要确认的合同 |
|---|---|
| [配置和 worker 注册](framework_integration/install_overlay.py) | 平台安装 config bridge，worker 在 MXFP4 补丁后安装 [hooks](framework_integration/sfa_recent128/hooks.py)。最终 VllmConfig 保留 `additional_config.sfa_recent128`。仅设置环境变量不能开启 W128。 |
| [原写入](framework_integration/sfa_recent128/native_hooks.py) | NATIVE 在 `_mxfp4_custom_kv_rmsnorm_rope` 取得量化前 BF16 latent、旋转后的 K RoPE，保留原 `_store_parallel_kv`，每层只写一次热环。DSA-CP 核对 gather 顺序。PROLOG_V3 则核对原有 recent128 provider 及写入次数，不能重复写。 |
| [注意力读取](framework_integration/sfa_recent128/serving_reader.py) | VA `AscendSFAImpl._execute_sparse_flash_attention_process` 到 `ServingRuntime.read`，使用原 INT32 TopK2048、block table、qcum 和 KV 长度。D512、R64、KV 头数 1、page128、每行 packed400 字节，local H 是 64 的正整数倍，Q/RoPE 为 BF16 普通 ND/NCHW 且满足 stride 和对齐检查。物理 R0/272B 不适用，单测 R0 用的是物理 R64 补零。 |
| [启动与 Graph](experimental/single_pass/batched_separate_query_bridge.cpp) | 仍用 `QsfaBatchedKvSplitLaunchNoPack`，ABI3、208B 描述符、112B 分片 tiling。每个 bucket 捕图前预热，回放时复用原地址，按步更新 valid、bank、position 和 epoch。 |
| [PD 传输](framework_integration/sfa_recent128/pd_mooncake.py) | 沿用已有 P 写和 D 导入。查真实请求的 SOURCE_READY、注册成功、D READ_END 成功、BF16 tail imported、ACK、SOURCE_RELEASE 和 pending 清零。若原服务仅传 C4，先补齐热尾传输或先测混部并注明，不能报 PD 通过。 |

若旧服务已经接通 Recent128，优先复用其生命周期和启动模板。在独立源码副本使用匹配的 profile，`inspect` 可报告 `legacy` 或 `pr199`。首次接入时执行下列命令。若为已托管的旧副本，在两条命令上都加 `--update-runtime` 并用原 profile。输出目录要在副本外。出现 `manual_port_required` 时核对上表，在隔离副本做最小适配，不强改哈希、不覆盖现场的 patch。

```bash
python "$F/install_overlay.py" --mxllm-root "$MX_TEST" --source-profile "$PROFILE" --check
python "$F/install_overlay.py" --mxllm-root "$MX_TEST" --source-profile "$PROFILE" --apply --output "$RUN/backup"
```

## 2　独立构建和精度检查

```bash
python "$V" build --out "$OUT" --jobs 4 2>&1 | tee "$RUN/build.log"
# 仅在已分配的单卡隔离进程运行，PHYS 是核实过的物理卡号，H 是实际每 rank 的 head 数
python "$V" gate --out "$OUT" --device "$PHYS" --heads "$H" 2>&1 | tee "$RUN/gate.log"
```

- 编译两份 `libqsfa_recent128_direct.so`，仅候选开启 `GLM_VA_B_READER`。使用现有 CANN 根目录，必要时将 `SFA_SDK_ROOT` 指向包含同一套 bisheng 和 aarch64-linux 的根。不要跨版本混合依赖。
- `gate` 每次运行都检查空闲状态。要求单卡映射，物理卡对应子进程的逻辑 0。若已分配环境明确有固定驱动预留，按实际已确认的系统预留设置 `GLM_IDLE_HBM_MB`，高于 2048 MiB 仍需显式空进程证据。无法确认空闲时不要启动。
- 同一输入验证 K8192、TopK2048、B1Q1、B1Q4、B2Q4、B1Q16。第一轮完整连续热区，第二轮回放打散热区并注入无效 padding。对 FP64 混合缓存参考验证相对 L2 ≤1%、最差行 ≤2%，验证 stale epoch 能锁存故障。基线和候选对应输出摘要必须逐项一致。真实模型的量化误差另测。
- 仅 `VA_READER_GRAPH_OK` 表示这组 reader 通过，未覆盖模型与服务。失败查 `$OUT/check-{baseline,candidate}/results.json`，控制失败不发布性能。

## 3　准备隔离的 A、B 服务配置

```bash
python "$V" stage --out "$OUT" --engine-json "$D_ENGINE" --dest "$RUN/d"
# 若分离部署且 P 用另一份配置，按同样方式准备 P，两轮 P 都保持 baseline
# python "$V" stage --out "$OUT" --engine-json "$P_ENGINE" --dest "$RUN/p"
export SFA_RECENT128_DIRECT_QUERY=1
for ARM in baseline candidate; do
  python "$F/serving_preflight.py" --engine-json "$RUN/d/$ARM.json" --check-host --output "$RUN/host-$ARM"
done
```

用实际 W128 ON 的 engine JSON，支持对象或字符串编码的 additional_config。仅有纯 C4 模板时需核实 `mla_kv_quant_mode=mxfp4`，在 stage 显式加 `--init-on-query-limit "$MAX_QUERY_PER_REQUEST"`。该上限取调度器真实值，需覆盖 chunk 和 MTP。首次接通还要验证写入、前缀复用和传输，先让 baseline 正常工作。不要把 Q4 写成 P 的容量上限。

沿用内网已验证的 GLM 启动器，在隔离副本中加载本轮 worker 代码，给每个测试实例分配独立工作目录、端口、设备和通信资源。A 加载 `$RUN/d/baseline.json` 且 `SFA_RECENT128_EXPECT_B_READER=0`，B 加载 `$RUN/d/candidate.json` 且 `SFA_RECENT128_EXPECT_B_READER=1`，二者都要让所有 D worker 继承 `SFA_RECENT128_DIRECT_QUERY=1`。P 固定原配置，若使用新 baseline 则设预期为 0。启动器参数名以实际代码为准，提交脱敏的启动差异。禁止重启或切换现有服务。

在测试实例上先跑真实请求。用已有 worker RPC 调 [collect_live_decode_state](framework_integration/collect_decode_state.py) 和 [validate_worker_serving](framework_integration/sfa_recent128/serving_runtime.py)，每个 rank 必须有实际读写、非空 fault buffers 且全零。记录每 rank 的库 SHA、local H、padding 后 T、S、fallback 原因。仅捕图时的 Python 计数无法证明重放路径。

## 4　确认实际命中，测服务性能

Profiler 单独采集有效 D decode 回放窗口。每个 CSV 取相同阶段。不要混入 P、预热或捕图。

```bash
python "$F/va_reader_trace.py" --expect baseline "$TRACE_A"/*/kernel_details.csv > "$RUN/trace-a.json"
python "$F/va_reader_trace.py" --expect candidate "$TRACE_B"/*/kernel_details.csv > "$RUN/trace-b.json"
```

未命中新内核时先查真实 T、H、格式、worker 导入路径与库 SHA。T 大于 8 走 S1 可如实报覆盖率。每个 D rank 至少一次实际命中且见归并后，再评估优化。服务计时关闭 profiler，保持相同硬件拓扑、模型、TP、MTP、图档位、前缀缓存策略和输入。优先用内网已有端到端工具，固定同一批 token ID，先单并发，再并发 8，分别报告预热与实际请求数、TTFT/TPOT 的 P50/P95、输出 tokens/s。另有 W0 纯 C4 对照时单列。

若测试服务兼容本机 OpenAI 流式 completions，可用下列小样本工具。准备 8 条经本地 tokenizer 确认的 8192-token 数组，每行一条 JSON。确保模型长度还留有 64 个生成位置。工具在温度 0 下检查输出文本与 token 数，文本对齐不能替代模型任务精度。正式测评沿用原数据集。

```bash
B=$F/va_pair_bench.py
COMMON=(--input "$PROMPTS" --model "$SERVED_MODEL" --max-tokens 64 --warmup 1 --repeats 2)
# 两个专用实例可同时运行时，每轮交替先后顺序
for C in 1 8; do
  python "$B" --a-port "$PORT_A" --b-port "$PORT_B" "${COMMON[@]}" --concurrency "$C" --output "$RUN/pair-$C.json"
done
```

只有一组测试卡时，在 A 和 B 各自的授权测试时间段分次执行 collect，再离线 compare。保持相同的模型别名。使用全新的输出路径。结果标明分次测量。

```bash
# 各实例就绪后分别运行，ARM 为 A 或 B，PORT 为对应测试端口
for C in 1 8; do
  python "$B" collect --arm "$ARM" --port "$PORT" "${COMMON[@]}" --concurrency "$C" --output "$RUN/$ARM-$C.private.json"
done
# 两次采集完成后
for C in 1 8; do
  python "$B" compare --a-file "$RUN/A-$C.private.json" --b-file "$RUN/B-$C.private.json" --output "$RUN/comparison-$C.json"
done
```

客户端 TTFT 取首个非空文本块，TPOT 为首末非空文本块时间差除以生成 token 数减一。流式合并、推测执行及网络会影响此口径。若接口不支持 usage 或固定长度，改用已验证的原评测工具。两版生成不一致时先查首次分叉、路由及缓存，不用失败请求计算收益。

## 5　返回给研发

只返回允许分享的脱敏摘要。写明 commit、环境版本、实际调用点及最小改动、两版库 SHA、Graph 结果、每 rank 命中和回退、fault、PD 传输、实际请求精度和服务性能表。并发不同或未命中的结果分开列。保留首次阻塞原因和已尝试的修复。完整模型、私有源码、配置、提示、响应、阶段哈希、路径、trace 与凭证均留在内网。
