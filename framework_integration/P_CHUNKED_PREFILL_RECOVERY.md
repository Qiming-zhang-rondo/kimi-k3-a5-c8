# P 节点长 prompt 恢复与对照测试

本任务接续 [ae752f8](https://github.com/Qiming-zhang-rondo/kimi-k3-a5-c8/commit/ae752f8842d1c26750c1017e353d0d4f468b1cb6)。P 曾把一个 11,452 token 的 prompt 排成单块，超过 Hot128 的 1,024 上限。现场将热环上限提高到 32,000 后已复现 OOM。按 32 个请求槽计算，每卡每层热环从 41.06 MiB 增长到 1,145.19 MiB。

## 只改 P 的启动参数

在现有 P 启动脚本或等价引擎配置中调整下列值，确保最终生效的每个参数只有一个来源：

| 参数 | 值 |
| --- | --- |
| `--enable-chunked-prefill` | 开启 |
| `--max-num-batched-tokens` | `32000`，整个调度步的总 token 预算 |
| `--long-prefill-token-threshold` | `1024`，单请求一次 prefill 的 token 上限 |
| `additional_config.sfa_recent128.max_query_chunk` | `1024`，恢复 Hot128 环形缓存上限 |
| `mxllm_serve.py` 的 `--query-limit`（若使用 wrapper） | `1024`，与现有 JSON 一致 |

前三项属于最终的 `vllm serve` 参数，在 wrapper 的 `-- vllm serve` 后。已有 Hot128 配置只改 `max_query_chunk` 这个键。其余 P 配置沿用本次部署，包括 DSACP、APC、Mooncake、`max_num_seqs` 和模型长度。D 保持已启动的 `serving_native` 配置。

已审阅的 VA scheduler 会在首块和续块应用 `long_prefill_token_threshold`。以现场进程的实际 scheduler 和生效参数为准。 [VA 调度代码](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/patch/platform/patch_balance_schedule.py#L545-L559)

## 复测顺序

1. 用调整后的 P 启动配置检查服务健康，记录 P 的实际 scheduler 类名、上述生效值以及空闲/加载后 HBM。D 无需因本次参数调整重启。
2. 经同一个 P/D 代理，以并发 1 重跑原来的长 prompt（输入 11,452、请求生成 720 token）。确认请求完整结束、P 仍健康，并从已有 scheduler 或 metadata 记录核对首块与续块的 `metadata.max_query_len` 最大值不超过 1024。缺采样时，仅在冒烟阶段于 P 的 scheduler 或 `_build_attention_metadata` 入口按调度步记录数值，关闭采样后再做性能测试。用全局单请求 query 长度，DSACP 本 rank 行数不适用。
3. 用同一请求重复前缀验证 APC，核对实际命中、BF16 热尾导入与 sticky faults。如果在新进程的有效分块下仍报 `previous prefix captures lack the post-producer callback`，保留首个异常和发生步骤。旧报错同轮出现，暂按两条错误分别核对。
4. 冒烟通过后，纯 C4 和 Hot128 两组 P 使用同一总预算 32000、同一单请求分块 1024、同一请求及并发，再比较 TTFT、TPOT 和吞吐。报告包含两组生效参数。

回传一份脱敏摘要即可，包含健康状态、实际最大 query chunk、长请求与 APC 结果、首个失败阶段或 A/B 指标。原始服务日志和部署凭据留在内网。
