# 恢复 D 侧的 Prolog V3 Recent128 写入

12 月 17 日的 D 侧日志显示 8 个 DP worker 已加载全部权重。D 按 VA 默认规则选中 `PROLOG_V3`，但实际加载的 `cloud_ops_turbo` 没有可调用的 `cloud_mla_prolog_v3_recent128`（`recent128_abi_version=1`），因此在初始化写入器时退出。P 的 DSACP 路径用的是 Native 写入。两端的 Hot128 reader 库已核对为同一摘要。

## 优先恢复 P 已有的 ABI1 包

历史提交 [fd7a60d](https://github.com/Qiming-zhang-rondo/kimi-k3-a5-c8/commit/fd7a60d) 记录了旧环境的双端安装。先在 P、D 各自实际启动服务的容器、Python 和环境下运行同一条命令。命令只检查包导出，不执行 NPU 算子：

```bash
python - <<'PY'
import sys
import cloud_ops_turbo as ops

fn = getattr(ops, "cloud_mla_prolog_v3_recent128", None)
abi = getattr(fn, "recent128_abi_version", None)
print("python:", sys.executable)
print("package:", ops.__file__)
print("provider:", getattr(getattr(fn, "__code__", None), "co_filename", None))
print("callable:", callable(fn), "abi:", abi)
raise SystemExit(0 if callable(fn) and type(abi) is int and abi == 1 else 1)
PY
```

1. 若 P 通过而 D 失败，先对比实际包路径和 CANN 版本。D 若已有同一构建，修正其启动环境指向该构建。否则从内网原始产物恢复与 D 版本匹配的一整套 Python 包、注册扩展和 custom OPP。保持 P 服务及 Hot128 reader 库摘要。把私有产物留在内网。
2. 用 D 最终启动环境复跑上面的探针。通过后保持 D 的 `--preprocess preserve` 和现有 PD、Graph、MTP、APC 配置。若使用 engine JSON，再跑 `serving_preflight.py --engine-json "$D_ENGINE_ON" --check-host`，检查 `host.provider_function_abi`、`host.original_prolog_exports` 和 reader ABI。
3. 启动 D 后看 `serving-*.json` 的 `layer_contract.selected_preprocess=PROLOG_V3` 和 `producer_kind=prolog`，再经 P/D 代理验证首请求、BF16 热尾导入、有效读写及零 fault。记录实际使用的 package 路径和构建标识。探针通过只代表宿主接口匹配，首请求仍须完成设备调用。
4. 若两端均找不到匹配产物，或无法在 D 导出 ABI1，才用下面的 Native 方案。回报一份摘要，包含两边的探针、D 选路、首请求结果和首个失败阶段。

## Native 备选，只切换 D

在 D 的隔离副本按原 profile 更新托管 overlay。使用 D 实际启动所用的 Python 和已有环境。保留 P 的启动脚本、两端已验证的 reader 库及参数。已有托管副本用下列命令，`BACKUP` 取副本外的新备份路径：

```bash
F="$REPO/framework_integration"
"$PYTHON" "$F/install_overlay.py" --mxllm-root "$MX_TEST" \
  --source-profile "$PROFILE" --check --update-runtime
"$PYTHON" "$F/install_overlay.py" --mxllm-root "$MX_TEST" \
  --source-profile "$PROFILE" --apply --update-runtime --output "$BACKUP"
```

若内网临时改过安装点，使用 [原部署方法](UNIFIED_HOT128_VA.md#2-装入实际-mxllm-启动链) 从已验证的干净 MXLLM 源创建 D 的新副本。更新后仅在 D 的现有 `mxllm_serve.py` wrapper 参数（`-- vllm serve` 前）加：

```text
--preprocess serving_native
```

若由 engine JSON 启动，给 D 的 `va_today.py stage` 加同一参数，或将 D 的现有 `additional_config.sfa_recent128.preprocess` 设为 `"serving_native"`。engine JSON 可用 `serving_preflight.py --engine-json "$D_ENGINE_ON" --check-host` 查 Native writer 和同一 reader 库的宿主依赖。wrapper 检查通过时输出 `preprocess=serving_native`。使用原 `--execute` 启动 D。

VA 在转换权重前选择 Native。已有的写入钩子在 RMSNorm 和 K RoPE 后、MXFP4 量化前取得 BF16，沿原链路写 MXFP4 主缓存，同时写独立热环。选路开关仅在 W128 serving 中生效。

## Native 成功证据

1. 检查 D 的 `serving-*.json`，`layer_contract.selected_preprocess=NATIVE`、`producer_kind=native`，且 `raw_tap_verified=true`。D 的 reader hash 继续与 P 对照。
2. 在原 Graph、MTP、APC 和并发设置下，经 P/D 代理发一条真实请求，核对 BF16 热尾导入、写入/读取有计数、fault 为零。覆盖 target Graph 回放、实际 draft 执行、并发 8 和重复前缀。若实际 drafter 也启用了 Graph，单独验证它的预热、捕获和回放。
3. Native 比 Prolog V3 多独立写入路径。TPOT 用同轮同设置实测；单算子的 reader 时间仅能衡量读取。裸机没有 `ais_bench` / `aiperf` 时，可用仓内纯标准库 [配对测试](../VA_TODAY.md#4确认实际命中测服务性能) 经真实代理测 TTFT、TPOT 和吞吐。

