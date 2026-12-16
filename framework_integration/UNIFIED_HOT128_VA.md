# GLM hot128 使用同一份 VA 库

P 和 D 都使用 `glm/recent128-va-1214` 的候选构建产物 `candidate/libqsfa_recent128_direct.so`。两端必须使用同一份二进制，以同一个 SHA256 启动。各端沿用自己的模型启动参数、设备和调度配置。

现有 VA ABI3 保留独立 Q/RoPE、请求 bank 与 epoch、原 TopK、C4 主缓存和 BF16 热环。候选把 BF16 热行搬运与冷行解码重叠、合并查询元数据读取，并按命中的热行搬运。独立实验的 `a26ffcb` 库只提供固定 B1Q4 的测试接口。VA 已移植其中适用的 BF16 读侧优化，服务产物由本分支构建。

| 实际调用的静态查询行数 T | 同一候选库内应看到的入口 |
| --- | --- |
| 1–4 且符合 NoPack 条件 | `qsfa_recent128_batched_kv_split_attention_nopack_b_reader`，S4 和 Head4 归并 |
| 5–8 且符合 NoPack 条件 | 同一个 B reader，S2 和 Head4 归并 |
| 大于 8 且符合 NoPack 条件 | `qsfa_recent128_batched_serving_nopack`，S1，无外部归并 |

T 是 padding 后本次调用的总查询行数。B2Q2 和 B1Q4 都是 T=4，B8Q1 是 T=8，B8Q4 是 T=32。按实际捕图档位和本 rank 的输入核对，不能只看请求并发数。小冷池、非普通 ND/NCHW 或非完整 64-head 组可能走原 packed 兼容路径，记录实际回退原因。P 大 chunk 走 S1，仍保留 C4＋BF16 hot128。

## 1. 一次构建并验证两份对照库

拉取任务提交，在实际启动环境复用同一 CANN 和 Torch-NPU。下列变量取自实际环境。 `OUT` 使用新的私有构建目录，`H` 是参与本次验证的真实 rank-local head 数。 `PHYS` 是已分配的空闲物理卡。

```bash
set -euo pipefail
REPO=$(pwd -P)
F="$REPO/framework_integration"
PYTHON=$(command -v python)
: "${OUT:?}" "${H:?}" "${PHYS:?}"
"$PYTHON" "$F/va_today.py" build --out "$OUT" --jobs 8
ASCEND_RT_VISIBLE_DEVICES="$PHYS" "$PYTHON" "$F/va_today.py" gate \
  --out "$OUT" --device "$PHYS" --heads "$H" --extended-batches
"$PYTHON" "$F/va_today.py" verify --out "$OUT" --heads "$H" --extended-batches
HOT128_SHA256=$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["libraries"]["candidate"])' "$OUT/reader-gate.json")
printf '%s\n' "$HOT128_SHA256"
```

已通过原版 Graph 门禁的双库可以复用。为补齐扩充用例，把原 `baseline/` 和 `candidate/` 构建目录复制到新 `OUT`，在新根跑 `gate --extended-batches`，无需重编 ASC。原报告保留。若另一端 H 不同，也用同样的二进制在另一个新根按该端 H 跑门禁，两个候选 SHA256 必须相同。构建目录的 SDK 路径须与实际容器相容。

`VA_READER_GRAPH_OK` 要求两臂的输出摘要一致，覆盖 B1Q1、B1Q4、B2Q2、B2Q4、B8Q1、B1Q16、B8Q4。回放会更新固定地址中的数据和有效行，并单独验证 stale epoch 能产生故障标记。所有形状通过后继续。

## 2. 装入实际 MXLLM 启动链

保留现有验证过的 P/D 启动模板。若测试副本已经按本仓安装并受管理，按 [原安装步骤](../VA_TODAY.md#mxllm) 用 `--update-runtime` 更新到本提交。旧副本未托管时，使用同版本干净的 MXLLM 源和 `stage_mxllm.py` 一次生成新的私有导入根。

```bash
: "${MX_SRC:?actual MXLLM source}" "${RUN:?private run directory}"
"$PYTHON" "$F/stage_mxllm.py" --source "$MX_SRC" --dest "$RUN/stage"
MX_TEST="$RUN/stage/mx"
```

若脚本报告版本或采集点不匹配，在实际私有源码按 [采集点核对](../VA_TODAY.md#resume) 完成移植。核对正确的 BF16 latent 和已旋转的 K RoPE，随后才进入原 MXFP4 量化。使用已审阅的绑定和来源，避免 loader 再导入 12 月 10 日的旧 overlay。

将同一套库、对应已通过报告及本次源码放到两端。两端的 `HOT128_SHA256` 都使用上一步生成的值。在 P、D 各自的私有 launch 脚本中保留现有环境设置及原最终参数，只把最后的 `vllm serve` 改成下面包装。 `ORIGINAL_ARGS` 是原模型及其参数的 Bash 数组，`QUERY_LIMIT` 取本端原设置或实际的单请求查询上限，覆盖 P chunk 和 D 的 MTP。

```bash
: "${REPO:?}" "${PYTHON:?}" "${MX_TEST:?}" "${OUT:?}" "${H:?}"
: "${HOT128_SHA256:?}" "${QUERY_LIMIT:?}" "${DIAG:?}"
export SFA_RECENT128_FUSED_ROUTES=1
export SFA_RECENT128_FUSED_QUERY_PACK=1
WRAPPER=("$PYTHON" "$REPO/framework_integration/mxllm_serve.py"
  --mxllm-root "$MX_TEST" --out "$OUT" --heads "$H"
  --arm candidate --expect-library-sha256 "$HOT128_SHA256"
  --query-limit "$QUERY_LIMIT" --diagnostics "$DIAG")
"${WRAPPER[@]}" -- vllm serve "${ORIGINAL_ARGS[@]}"
"${WRAPPER[@]}" --execute -- vllm serve "${ORIGINAL_ARGS[@]}"
```

第一条只检查参数和产物，第二条在已分配的测试实例启动。两端都写 `--arm candidate`。wrapper 为 worker 设置 `DIRECT_QUERY=1`、`EXPECT_B_READER=1` 及预期库 SHA256。worker 在加载模型权重前比对实际 NoPack bridge 的库摘要和版本标记。原启动器如需显式补主 MLA 模式，两端都可给 wrapper 加 `--enable-main-mxfp4`。原 `indexer_kv_dtype` 单独保留。

沿用既有 PD 和 APC 配置。采用本次 AscendStore 模板时，保持 [Mooncake 配置门禁](MOONCAKE_PROTOCOL_FIX.md) 已通过的有效配置。

## 3. 用真实请求验证库、内核和缓存

先发一条经代理实际经过 P→D 的温度 0 请求。确认输出和 BF16 热尾导入、释放通过，再做以下三组。保留配置要求的 Graph、MTP、APC 和 chunked prefill 设置。

- P 采一个已预热且实际 T>8 的 prefill 窗口。
- D 采一个实际 T≤8 的 decode 回放窗口。先用较低并发，再用多请求确认仍能命中小 T 档位。
- D 另采一个实际 T>8 的 decode 窗口，确认较大批次能正常生成并走 S1。用并发、每请求实际 query 数及捕图档位证实 T，未触发时补一组负载。

在同一组实际 worker RPC 分别调用 `collect_decode_state.collect_live_decode_state` 和 `sfa_recent128.serving_runtime.validate_worker_serving`。每个 P、D rank 的 `states[*].direct_reader_libraries` 都应报告同一 `HOT128_SHA256` 和 `va_b_reader_version=1`。检查 hooks 已验证，实际读写存在，fault 缓冲非空且全零。准备阶段元数据用于确认加载和形状，运行期命中用设备 trace 核对。

从实际预热后的 P prefill、D 小 T decode、D 大 T decode 分别导出 profiler 的 `kernel_details.csv`。每组只保留目标阶段，每 rank 一个文件。提供本端真实的 `--rank-count` 和逐个 `--rank-trace` 参数，rank 从 0 连续编号。以下以两个 rank 为例，每端按实际数提供全部文件。

```bash
"$PYTHON" "$F/va_reader_trace.py" --expect s1_nopack --rank-count 2 \
  --rank-trace 0 "$P0_CSV" --rank-trace 1 "$P1_CSV"
"$PYTHON" "$F/va_reader_trace.py" --expect candidate --rank-count 2 \
  --rank-trace 0 "$D0_SMALL_CSV" --rank-trace 1 "$D1_SMALL_CSV"
"$PYTHON" "$F/va_reader_trace.py" --expect s1_nopack --rank-count 2 \
  --rank-trace 0 "$D0_LARGE_CSV" --rank-trace 1 "$D1_LARGE_CSV"
```

严格检查会拒绝缺 rank、旧入口混入或错误归并。若 profiler 把同一文件混入不同阶段，重新切出目标窗口再检查。完整设备 trace 留内网。对配置实际开启 Graph 的解码，再核对相同请求窗口发生回放。若此部署使用原 c09 ACLGraphWrapper，可复用 `live_aclgraph_probe.py` 已有 worker RPC 探针与 profiler 窗口配对。

## 4. 一次完成对照并回传

保留现有可运行的回退配置。要做服务 A/B，A 两端都用 `--arm baseline` 及同一个 baseline SHA，B 两端都用 `--arm candidate` 及同一个 candidate SHA。两套均开启 hot128。若只具备一组授权卡，按实际窗口分时复用，性能用既有评测工具在 profiler 关闭时采集。

用相同的 token IDs、温度 0、MTP、prefix cache、batch/token 上限和 Graph 档位。至少覆盖单请求、并发 8、较大 T、多块 prompt 和前缀重复请求。检查真实请求输出一致、热尾传输和 fault，再记 TTFT/TPOT 和吞吐。使用原服务结果表或 [配对工具](../VA_TODAY.md#4确认实际命中测服务性能)。单算子结果不能替代这组服务结果。

回传一个获准脱敏的 JSON，含任务 SHA、两端候选 SHA、实际 P/D rank 数、扩展 Graph 门禁、每 rank 内核计数、实际档位与回退、PD 热尾和 APC 验证、输出一致性及性能。若失败，保留本地首个错误，明确是加载、选路、Graph、缓存还是服务计时阶段。只提交获准摘要，原始日志与凭据留在内网。
