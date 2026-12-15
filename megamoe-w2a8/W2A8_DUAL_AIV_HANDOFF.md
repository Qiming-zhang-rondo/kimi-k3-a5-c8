# W2A8 双 AIV 解码：实测结论与交接（Qiming agent，2026-12-15）

最新结果见[复测记录](W2A8_EP8_RESULTS.md)。`direct8` 和 `push8` 的性能对照只接受每卡 M=2。

目标：H=5120 EP8 小批量（M=1..8）的 W2A8 decode 整层延迟要明显优于 W4A8，并尽量逼近/超过 W4A4。

本文件汇总我这边的探针数据、kernel 集成尝试、踩到的死锁与排查结论；主线已由另一位 agent 落了
`push8`/`direct8`（08d1af9），本文最后给出建议的接手步骤。

## 1. 当前分支已有内容（`feat/megamoe-w2a8-decode`）

- `b79f60a` 双 AIV 供给带宽对照探针（`dual_credits`/`dual_l0`/`dual_small`/`half72`/`half80`/`half88` 等）。
- `7a5784e` 共享权重 L2 复用提示扩展到 M≤8（`track_shared_reuse`）。
- `08d1af9` 可选双 AIV：`push8`(38) 仅把回传槽从 16 收到 8；`direct8`(39) 让两条 AIV 各展开 K=128，
  AIC 等两个 subblock 的 L1B full（`kL1BFull1{5}`），AIV1 等 `kL1BEmpty1`，AIV1 的 88 KiB 缓冲
  放在 `kTableStart` 之后（需要 `push8` 空出的空间）。仅 H=5120 / MXFP2 / striped / M=0..2 显式选择。

## 2. 关键实测数据（node-241，容器 `w2a8-qiming`）

### 2.1 单 AIV 供给探针（ns/tile，H=5120，见 `tests/aiv_probe.py`）

| stage | W4A8 | W2A8 paired | W2A8 hybrid8 |
| --- | ---: | ---: | ---: |
| 纯解码 | 249.11 | 325.04 | 250.02 |
| 解码 + 写 L1B | 387 | 403.13 | 406（≈403） |
| 完整 pipeline（credits） | 390.07 | 413.10 | 415.12 |

结论：单 AIV 的 W2A8 瓶颈是 **UB 带宽**（V 写 64 KiB + MTE3 读 64 KiB），不是解码指令
（paired 325 → hybrid8 250，`decode_write` 都约 404 ns）。W2A8 在“B 供给”这一项上其实比
W4A8 慢 ~6%，只靠 HBM 读量减半（16 KiB vs 32 KiB/tile）补回来，所以整层 W2A8 ≈ W4A8。
W4A4（L1B 只写 32 KiB）在另一位 agent 的 `a4perf` 中 M=8 serial 领先约 11%（131.8 vs 146.4 µs）。

### 2.2 双 AIV 探针（本次新增，在 `qiming/w2a8-split-wip` 分支）

| stage | 说明 | ns/tile |
| --- | --- | ---: |
| `write` | 单 AIV 写 64 KiB 到 L1B | 310.58 |
| `write2` | AIV0/AIV1 各写 64 KiB 到 L1B（同时） | 310.26 |
| `credits` | 单 AIV 完整流水（paired 解码） | 413.10 |
| **`split`** | **AIV0 做 K[0,128)，AIV1 做 K[128,256)，各写同一 L1B 槽的 32 KiB，AIC 等两个 subblock** | **228.89** |

`write2` 证明 UB→L1B 写带宽是**每 AIV 独立**的（两个 AIV 并发时每块时间不变）；`split` 端到端
验证了 K 对半切分可行（1.80×），且输出与 reference 逐字节一致。

### 2.3 整层（EP8 8 卡，fused 图回放，seed 9013，15 samples × 5 replays，µs P50）

共享权重 L2 提示（M≤8）前后（已在 7a5784e 合入）：

| M | paired 旧→新 | balance 旧→新 | w8 旧→新 |
| ---: | --- | --- | --- |
| 2 | 103.37 → **98.98** | 103.81 → **100.71** | 115.30 → 111.92 |
| 4 | 114.25 → **112.05** | 113.99 → **111.69** | 132.60 → 130.65 |
| 5 | 121.43 → **118.58** | 120.66 → **118.18** | — |
| 8 | 133.84 → **132.22** | 134.59 → **133.29** | — |

另外试过“分组 lookahead + fast2 解码”的 producer 16（`pairedl`/`balancel`）：无收益（慢 0.5–2 µs，
stripe 气泡不是瓶颈），已回退。

## 3. Kernel 集成尝试与死锁分析（`qiming/w2a8-split-wip`，未跑通，留作参考）

我在 `qiming/w2a8-split-wip`（基于 `6a1ce8f` = `5b710ee` + 我的 `write2`/`split` 探针 + 共享提示）
上做了一版 split 集成：variant 32/33（`split`/`splitb`，对应 paired/balance 调度），AIV0 做 K 前半、
AIV1 做 K 后半，AIV1 的 producer 在 epilogue 轮询里推进，GM 计数器做 credit/done 中继。

**已确认可行/有帮助的部分：**

1. AIV1 的 producer 若在 V/MTE3 里放跨管 wait，会和 epilogue 的 FIX-credit 路径形成环：
   - epilogue 在 V 上等 FIX（`kLinear1Full`），FIX 等 epilogue 的 MTE3 `kLinear1Empty` 通知，
     而该通知排在权重写的 MTE3 wait 后面，权重写又在等 V 的解码完成。→ 死锁。
   - 修法一：AIV1 linear1 的 FIX 等待改用 `PIPE_S`（`wait_intra_block<PIPE_S, 1>(kLinear1Full, …)`），
     让 V 管道不再被 epilogue 占住。
   - 修法二：AIV1 producer 改为**标量节拍**（V 只放 decode VF，MTE2 只放 read，MTE3 只放 copy；
     用 `PIPE_*→PIPE_S` 事件让标量等完成），不再往共享管道塞阻塞 wait。
2. 把 AIC 等 AIV1 半块的 `wait_intra_block` 从 `PIPE_MTE1` 换成 `PIPE_S` 后，整层 **precision 完全 exact**
   （说明 AIV1 的 done 标志、数据顺序、生产者本身都是对的）。
3. `publish_block_progress` 内部 `asc_sync_pipe(PIPE_MTE3)` 会等 MTE3 排空；producer 若有阻塞的
   MTE3 wait 排在它前面，会把 AIV1 的 scalar 卡死，进而卡住 dispatch 发布。

**未解决 / 需要注意的现象：**

- AIC 用 `wait_intra_block<PIPE_MTE1, 1>(kL1BFull1, …)` 等 AIV1 的 flag 时挂死；flag 基址 0/4/5/8
  都试过（5 也挂），而同样的 flag 改到 `PIPE_S` 是 exact 的。注意 `08d1af9` 里用的是
  `kL1BFull1{5}` 且 AIV1 同时等 AIC 的 `kL1BEmpty1`，并在 `advance_epilogue` 里**按 stripe 整段提交**
  （仅当 dispatch/linear1-ready 就绪才 stage），结构与我的“轮询增量 producer + GM 中继”不同；
  因此我这边挂死的具体触发条件还没完全收敛到一条硬件规则（候选：AIC `PIPE_MTE1` 对 subblock-1
  的 intra wait 行为/flag 4 保留/我的合并通知路径的另一处环）。**建议以 `direct8` 的结构为准。**
- 我最后试的 “AIV0 合并信号” 变体（AIV1 写 done 计数 → AIV0 轮询后再发 `kL1BFull`，AIC 只等 subblock 0）
  仍然挂死（AIC `kDispatched seen=0`、MTE1 卡在 L1B wait），未继续深挖。

## 4. 建议 Codex 接手的下一步

1. **先验证并量化 `direct8`**（当前主线最可能的赢家路径）：
   ```bash
   # 由 tests/with_idle_ep8.sh 抢 /tmp/npu241.lock，避免和另一位 agent 抢 241 的卡
   bash tests/with_idle_ep8.sh bash run.sh perf \
     --weight-format mxfp2 --hidden-size 5120 --capacity 4096 \
     --compare-w4 --sizes 2 --seeds 9013 --patterns uniform --modes fused \
     --variants front2 push8 direct8 --samples 15 --repeats 5 --output results/m2-direct.json
   ```
   先看 precision（`w2_direct8_fused` 是否 exact）与 P50；再和 `front2`/`push8` 对比，确认
   `push8`（回传槽 16→8）本身没有回退，以及 `direct8` 相对 `front2` 的净收益。
2. **对 W4A8 / W4A4 做同 harness 对照**（`--compare-w4`）；目标：M=2（以及若扩展到 4/5–8）
   相对 W4A8 快 **15–20%**（按 Amdahl：B 供给约占 core 一半，413→229 ns/tile ⇒ 整层 ~15–18%）；
   对 W4A4 现实目标是打平~略胜（W4A4 只写 32 KiB L1B）。
3. **看 `direct8` 能否从小 M 扩展到 M=4、5–8**，以及是否值得进 `auto`（目前 auto 仍走旧策略）。
   注意 AIV1 的 88 KiB 依赖 `push8` 的 8 个回传槽；若 M 增大后回传压力上升，需复核 `push8` 的代价。
4. **检查 `direct8` 的边界/鲁棒性**：M=0 rank、hot/spread/ring 路由模式、多个 seed、多次 graph replay；
   AIV1 producer 在 epilogue 内 stage 的写法若在别的模式下挂死，可参考本文第 3 节的 V/MTE3 环与
   `PIPE_S` FIX 等待两条经验。
5. 若 `direct8` 稳定但整层收益不足，再评估：AIV1 UB 预算（88 KiB 之外的空间）、`kTiles` 分组
   预取、以及把 K 半切与 hybrid8 解码结合（AIV1 侧解码还有余量）。
6. 我的 WIP 分支保留 `write2`/`split` 探针（`bash run.sh aiv --decoders paired --stages write write2 decode_write credits split --short 36 --long 90 --samples 11`）
   与上述 split kernel 集成，供参考；不建议直接合入主线。

## 5. 复现环境

- node-241：`/root/w2a8-qiming`（容器 `w2a8-qiming`，repo `/work/repo/megamoe-w2a8`，分支
  `feat/megamoe-w2a8-decode`）。`source /usr/local/Ascend/cann/set_env.sh`；host 扩展
  `bash run.sh build`；offline 编译 `W2_PROBE_MODEL_HIDDEN=5120 W2_PROBE_VARIANTS=direct8 bash run.sh compile`。
- 241 卡共享：另一位 agent 常用 8 卡；跑之前用 `tests/with_idle_ep8.sh` / `/tmp/npu241.lock`。
- 我的 WIP 分支：`qiming/w2a8-split-wip`（`write2`/`split` 探针 + split kernel WIP；
  `mega_moe.hpp` 为 AIV0 合并信号变体，当前会挂死，仅为排查记录）。
