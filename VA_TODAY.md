# GLM Recent-128 在 MXLLM 上的服务验证

<a id="resume"></a>
## 从 64c26d7 继续接入

[内网回传](evidence/a0f03d5_va_results.json) 已有 VA_READER_FILES_OK。[此前的 Reader Graph](evidence/cc61e88_va_results.json) 两版都通过。复用同一构建根目录和已验证配置，保持历史 MXFP4、最近 128 个位置命中时取 BF16、原 TopK。不要搬单算子 Bfull 或 FP8 热环上服务。

### 1. 在实际服务容器内核对版本

确认是获准的独立测试环境。只读取原源码，禁止删除旧包、重启原实例或改动其他人的文件。先执行 `npu-smi info`。无分配的空闲卡时，先移植源码并完成离线启动检查。用真实 worker 的 Python 及其导入路径，从算子仓库根目录运行。

```bash
set -euo pipefail
TASK=$(git rev-parse --short=7 HEAD)
REPO=$PWD
F=$REPO/framework_integration
V=$F/va_today.py
RUN=$(mktemp -d)
PYTHON=$(command -v python)
# MX_SRC 指向含 ascend_vllm 的原始 MXLLM 根目录。OUT 含上次 reader-gate.json 和双库。
# H 是实际每个 rank 的 head 数。沿用本次已核实的值。
: "${MX_SRC:?}" "${OUT:?}" "${H:?}"
VA_ROOT=$("$PYTHON" -c 'import importlib.util as u, pathlib; s=u.find_spec("vllm_ascend"); assert s and s.submodule_search_locations, "use actual worker Python"; print(pathlib.Path(next(iter(s.submodule_search_locations))).resolve().parent)')
"$PYTHON" "$V" inspect --mxllm-root "$MX_SRC" --va-root "$VA_ROOT" | tee "$RUN/source.json"
"$PYTHON" "$V" verify --out "$OUT" --heads "$H"
```

若仍缺 `sfa_v1.py` 或 `context_parallel/sfa_cp.py`，在 worker 实际安装位置找出 AscendSFAImpl 和 DSACP 等价入口。检查当前请求是否需要 CP。若类名或模块迁移，在实验分支同步适配 native_hooks、serving 路由和 collect_decode_state，确保诊断对应实际挂载的类。不要仅改状态或去掉类检查。

### 2. 在新的导入目录安装，解决旧包冲突

```bash
"$PYTHON" "$F/stage_mxllm.py" --source "$MX_SRC" --dest "$RUN/stage" | tee "$RUN/stage.json"
MX_TEST=$RUN/stage/mx
"$PYTHON" "$V" inspect --mxllm-root "$MX_TEST" --va-root "$VA_ROOT" > "$RUN/isolated.json"
```

脚本仅复制 `ascend_vllm` 到新建目录，不复制同级旧包。它只在三个文件能还原到已审核摘要时移除副本中的旧钩子，再正常检查、安装、复验。源文件和源包保持不动。成功时为 `MXLLM_ISOLATED_READY`，后续跳过重复安装和构建，直接到 [MXLLM 接入](#mxllm)。不要将 `managed_check_required` 解读为需要再装一次。

**如果出现 tap lines 或未匹配 profile，继续做源码移植。** 优先取同版本干净源码至个人实验目录。对照上一步的行号，先确认是否已有手动采集，再核对 k_nope 已归一化、k_rope 已旋转、首次 npu_dynamic_mx_quant 尚未执行，确保唯一一次 capture_native_kv(impl, k_nope, k_rope)。旧钩子若非标准形式，只在私有副本中移除已核实的旧接入代码。保留当前分支原有业务逻辑。若 prefix_shape 真实位置不同，以实际计算顺序为准，在内网实验仓为该版本加入精确匹配的安装变换、逆向复核和对应测试，同时核对 va_today 与 worker 采集探针。禁止绕过顺序、生命周期或摘要检查。

核对 worker 先导入 MXFP4 补丁再安装 hooks，platform 在初始化前接入 bridge。审核干净三文件差异后，使用新目标目录重试；只有经独立复核的版本才传 `--reviewed-sha256 "$PATCH_SHA" "$WORKER_SHA" "$PLATFORM_SHA"`。不要自动信任现有未托管目录的哈希。若需要原仓库的其他资源或扩展，复用同版本完整隔离源码及其依赖，在其中执行原安装器检查和安装，不要在原环境更新包。

### 3. 本轮验收与回传

优先打通一组真实单请求。P 固定 baseline，D 先 baseline 后 candidate，分别从同一 MXLLM 最终命令传参，预检后在隔离资源实际启动。仅有单组卡可分时测。仅能混部时显式记录，不报 PD 成功。逐个 D rank 记录 mxllm_hooks.verified、实际回放小 T 内核命中、fallback、fault 全零、输出 token 一致性。PD 另核对 BF16 热尾传输及生命周期。最后按第 4 节测 TTFT、TPOT 和吞吐，未命中、缺少对照或精度不通过不下性能结论。

同分支回传获准的脱敏 `evidence/<任务短SHA>_va_results.json`。区分接单、隔离移植、参数检查、真实启动、真实命中和性能验证。失败写明首个阻塞、已尝试的修复及下一步，不上传任何私有源码、主机信息、路径、配置、日志或输入输出内容。原始资料保留在内网。

## 适用条件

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

<a id="mxllm"></a>
## 3　把 Reader 接到 MXLLM 的最终启动命令

先按第 1 节把当前版本的三个接入点安装到独立 MXLLM 副本。已有旧版托管副本需用 `--update-runtime` 更新。保留原 MXFP4 写入和 PD 传输。按实际启动方式选下面一条路径。

### MXLLM 直接运行 vllm serve

隔离测试脚本中，在加载 shell 环境及构造原参数之后，将最后的 `vllm serve` 包一层 [mxllm_serve.py](framework_integration/mxllm_serve.py)。P、D 各自保留原脚本的完整 argv。下方 `ORIGINAL_ARGS` 是原命令 `serve` 后的 Bash 参数数组，可直接原样保留原脚本的行和引号。使用本次授权的设备、通信组、日志路径和端口，核查旧脚本无共享清理操作。不要执行生产启动脚本来做预检。

```bash
WRAPPER=("$PYTHON" "$REPO/framework_integration/mxllm_serve.py"
  --mxllm-root "$MX_TEST" --out "$OUT" --heads "$H"
  --arm "$ARM" --query-limit "$MAX_QUERY_PER_REQUEST"
  --diagnostics "$RUN/$ROLE-$ARM-diag")
# 两条命令均须在脚本内保留全部原始参数。第一条只检查，第二条在确认隔离资源后启动测试实例。
"${WRAPPER[@]}" -- vllm serve "${ORIGINAL_ARGS[@]}"
"${WRAPPER[@]}" --execute -- vllm serve "${ORIGINAL_ARGS[@]}"
```

- `REPO` 是此算子仓库的绝对路径。使用 MXLLM 实际环境中的 Python 和 vllm。P 固定 `ARM=baseline`，D 依次 `baseline` 和 `candidate`。混部则整个实例按 A、B 分开。各端的 H 使用真实 local heads，查询上界按本端调度器确定。
- 脚本会检查 MXLLM 插件注册和白名单、已安装补丁、原始 Reader 报告和两份库。它在当前子进程中将独立副本排到 PYTHONPATH 首位，设置 direct query、预期版本和预期 MXLLM 根目录。不覆盖原 `--additional_config` 的其他字段。
- **只有 `indexer_kv_dtype=fp8` 时，主 KV 模式仍未指定。** 如果本次就是要启用主 KV 的 C4，在两组 WRAPPER 都加 `--enable-main-mxfp4`。它仅补缺少的 `attention_config.mla_kv_quant_mode=mxfp4`，保留 indexer 的值和原 `--kv-cache-dtype`。已显式配置其他主 KV 模式会报错，先核对测试模板。
- `MXLLM_ARGV_OK` 只代表启动检查通过。对实际 worker 运行 [collect_live_decode_state](framework_integration/collect_decode_state.py) 并核对 `mxllm_hooks.verified`、`mismatched_modules`、`runner_class` 和 `runner_methods`。若实际类为独立 V2，当前 V1 runner hook 不会自动覆盖，需适配真实元数据入口。不要通过修改白名单或静默改变 runner 绕过这个问题。然后执行下方 worker 故障核验和第 4 节。

### 已有 engine JSON 的启动器

若不走上面的包装入口，在两端实际 worker 环境中指定 `SFA_RECENT128_EXPECT_MX_ROOT` 为已装补丁副本的绝对路径，并确保该副本位于 PYTHONPATH 首位。使用原生配置路径。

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
