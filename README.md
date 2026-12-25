# GLM‑5.3 · Hot128 融合稀疏 Attention

**本分支供代码评审，尚未通过生产可靠性验收。** 保留 QLI 选中的 TopK 与 MXFP4 主缓存。对每个 Query，在选中集合内用 BF16 读取最近 128 个位置，其余位置从 C4 主缓存取数。当前块直接读已有的 BF16 数据。P 每层只持久保存 128 行历史。

[算子源码](hot128/ring128/) · [P 端接入](hot128/p_overlay/) · [D 端与共同代码](framework_integration/sfa_recent128/) · [构建和复现](hot128/README.md) · [单算子原始配对](hot128/results/paired.jsonl)

## 版本和结论

| 范围 | 做了什么 | 验证到哪一步 |
|---|---|---|
| 固定 128 行的原版 | P 按层直读当前块，先读后提交。D 保持原实现 | 已做 1P1D，APC、MTP3、跨机交接均有记录。长请求仍有个别无有效增量的流 |
| 本分支的大 Prefill 优化 | 有效前缀裁剪、避免冗余掩码、按需创建备用计划、复用输出 | A5 单算子 10 组 A/B，1P1D 实测见[服务报告](hot128/results/service.md)。独立组仍有空流，未做本版 GPQA |
| D 按调度预算缩容 | 启动时可选，64 token 预算时从 1152 缩至 256 行，保留 128 行窗口 | [参数和命中检查](hot128/README.md#d-端按预算缩容)。[A5 实测](hot128/results/d256.md)每卡主 KV 容量中位数增加 17.3%，独立长请求仍有无效流 |
| PD 混部 | 若共用一个实例，可免去跨机传输的热尾缓冲 | 固定 128 直读当前仅对 P 的 eager 路径启用。混部路径待适配 |

A5 单算子在 H64、TopK 2048 满行时，本地 3968 行从 15.533 ms 降至 13.547 ms，4000 行从 15.527 ms 降至 13.517 ms。两项配对降幅分别为 **12.75% 和 12.93%**。对照为同进程、同库的固定 128 行旧入口。10 组中两版输出、写回的 BF16 历史和标签逐元素相同。[测量范围与全部形状](hot128/results/operator.md)

## 算子流程图

[① 主缓存、分块与提交](hot128/docs/01-write.svg) · [② 融合 Attention 内部](hot128/docs/02-attention.svg) · [③ 跨机交接](hot128/docs/03-transfer.svg)

### 01　主 KV 写入、当前块直读与历史提交

![P 端写入主缓存和路由，Attention 后保存 APC 与 MTP 状态，最后提交历史](hot128/docs/01-write.svg)

### 02　AIV 与 AIC 的计算流水

![分离查询和有效前缀、冷行反量化与热行直读、MM1、Softmax、MM2 和输出归约](hot128/docs/02-attention.svg)

### 03　P/D 的主 KV 与热尾交接

![Mooncake 主 KV 路径、热尾收发与 APC 恢复、D 端 MTP 解码](hot128/docs/03-transfer.svg)

## 同事从哪里开始看

1. [每步的路由表和历史环](hot128/p_overlay/shared_prefill.py) 与 [本层提交时序](hot128/p_overlay/direct_prefill.py) 控制跨块、APC 快照和 MTP 回滚。相同槽位上的多次写入只保留本次最新有效位置。
2. [读热行](hot128/ring128/chunk_reader.h)、[提交历史](hot128/ring128/chunk_commit.asc)、[有效前缀](hot128/ring128/p_fast/prefill_tiles.h) 和 [A5 内核生成](hot128/ring128/p_fast/device.py) 是重点。冷行 MXFP4 反量化为 BF16 后参与 QK 和 PV。
3. [P 端算子选择](hot128/p_overlay/serving_reader.py) 保留 S1/S2/S4。只对符合条件的大 T 启用新 S1。[D 端入口](framework_integration/sfa_recent128/serving_reader.py) 沿用原图路径。
4. P、D 通过 MooncakeConnectorV1 交接主 KV 与已提交的热尾。[发送端](hot128/p_overlay/pd_mooncake.py) 与 [接收端](framework_integration/sfa_recent128/pd_mooncake.py) 共用 `recent128_tail_v2` 协议。

## 显存按单卡核算

历史配置为 79 层、每行 1168 字节，P 有 32 个请求槽，D 每个 DP 有 16 个请求槽。每端另有 16 个 APC 快照槽。单请求 1024 是分块上限，热窗口固定 128。P 的主 KV 预算变化和启动后注册的传输区分别列出。

| 配置 | 常驻热环和 APC 估算 | 已记录的主 KV 可用量 | 额外热尾传输注册区 |
|---|---:|---:|---:|
| P 纯 C4 | 0 | 11.98 GiB | 0 |
| P 最早版，每槽 1152 行 | 3.344 GiB | 8.63 GiB | 362 MiB |
| P 固定 128 行直读 | 0.528 GiB | 11.45 GiB | 362 MiB |
| D 纯 C4 | 0 | 8.87 GiB | 0 |
| D 实测每槽 1152 行 | 1.760 GiB | 7.11 GiB | 182 MiB |
| D 可选每槽 256 行 | 0.528 GiB | 8.34 GiB | 182 MiB |

以上为之前版本的分配记录。P 的 0.528 GiB 包含约 360 MiB 的热环和 180 MiB 的快照。注册区另有对齐开销。临时张量、图、通信和分配器峰值要单独测。不能用单层几十 MiB 代替整卡开销。

本分支从 `0e84686` 派生。旧任务、旧启动指令和早期实验仅作[历史背景](README-historical.md)。请以本页及 `hot128/` 的复现步骤为准。
