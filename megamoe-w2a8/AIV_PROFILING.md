# 读懂 950DT 上的 AIV0 性能

## H=5120 最终复测

默认策略只改一段。自定义 MXFP2 在 H=5120、每卡 M=2～8 时，`auto` 选择 `paired`。M=1 和 M=9～64 仍用 `mask`。H=3072、INT2、空卡和更大批次保持原策略。可用 `w2_variant='mask'` 复现旧的小批量路径。

### 为什么选 paired

同一版代码，950DT 单卡 32 个活跃 AIV0，41 轮计时。表中单位是 ns/块，每块 256×256。最后一列包含从全局内存读、解码、写 L1 和槽位同步，AIC 只归还槽位。

| 路径 | 仅解码 | 完整权重流水 |
| --- | ---: | ---: |
| W4 | 248.48 | 388.58 |
| mask | 409.49 | 427.65 |
| paired | 326.11 | **414.67** |
| hybrid | 251.86 | 431.99 |
| hybrid8 | **250.19** | 415.46 |

`hybrid` 每个打包字节的第 1、3 个值用位运算，第 2、4 个值并行查表。`hybrid8` 将 8 组独立向量交错处理，解码比 W4 多 0.69%。`paired` 的完整权重流水与 `hybrid8` 相差约 0.2%，实际选型依据是整层复测。

在另一轮固定输入测试中，`paired` 和 `hybrid` 单独解码为 325.60 和 251.62 ns。只加回写 L1，两者变为 403.80 和 415.11 ns。加回读取和槽位信号后是 414.46 和 431.43 ns。性能顺序在第二步就已反转。单段独立运行时省下的 74 ns 不能从完整流水直接扣除。Vector 和 MTE3 都访问 UB，同时运行时的访存节奏和等待会改变。上述差分能定位到同时解码和写 L1 的组合，不能单独证明某种硬件冲突是唯一原因。

### UB 容量和等待

当前 AIV0 以 256 KiB 为上限。三块压缩权重共 48 KiB，解码后每块 FP8 占 64 KiB，双缓冲占用合计 176 KiB，三缓冲合计 240 KiB。L1 里另有三个 64 KiB 权重槽，增加 UB 槽数不会扩大 L1。单独改变解码输出的 UB 槽数，在预研版测得下表。

| 完整权重流水，ns/块 | 一槽 | 两槽 | 三槽 |
| --- | ---: | ---: | ---: |
| mask | 766.48 | 427.62 | 417.04 |
| paired | 684.34 | 414.60 | 413.64 |
| hybrid | 599.52 | 431.65 | 431.27 |

第三槽在 `mask` 上有小幅收益，整层表现随尺寸和顺序变化。保留 `mask3` 供复测。微测用 `credits1`、`credits`、`credits3` 对照。W4 的四个输入槽占 128 KiB，不能再分配三个 64 KiB 解码槽。

### 八卡整层与精度

H=5120、路由宽度 1536、Top-12、EP8、均匀合成路由。最终验证使用三个新种子 991、1663、2357，两次运行交换 `auto` 和 `mask` 的捕获顺序，每次 31 轮，每轮 8 次连续回放取平均，每轮用最慢卡。表内各列先按同一 M 和种子平均两个顺序的 P50，再取三颗种子的中位数。单位 µs。

| 每卡 M | W4 | 旧 mask | 新 auto |
| ---: | ---: | ---: | ---: |
| 2 | 103.21 | 102.55 | 102.00 |
| 3 | 111.12 | 110.75 | 109.46 |
| 4 | 116.61 | 116.40 | 115.08 |
| 5 | 125.30 | 125.58 | 123.98 |
| 6 | 132.84 | 132.93 | 130.67 |
| 7 | 137.49 | 138.02 | 136.02 |
| 8 | 140.18 | 140.80 | 138.52 |

在 7 个 M × 3 颗种子的 21 对结果上计算耗时降幅，再取中位数。对旧版，P50 下降 1.42%，P95 下降 1.09%（15/21 对改善）。对 W4，P50 下降 1.32%，P95 下降 2.11%（18/21 对改善）。两种捕获顺序单独看，P50 分别有 41/42 和 42/42 次更低。这些是同一台机器的重复测量。M≥9 的两个标签实际选择同一模板，仍观察到位置相关的时延差异。较大 M 的差异不计作优化收益。未达到整层 2 倍提速。

融合入口在 6 个 M × 6 种路由场景（均匀、热点、稀疏、空卡、空卡收热点、各卡行数不同）上通过 252 项输出和计数核对，以及 12 项投影检查。W8 使用同值权重。这里验证的是内核数值一致性，未评估真实模型压缩损失。

```bash
bash run.sh aiv --decoders w4 mask paired hybrid hybrid8 --stages decode credits --samples 41
bash run.sh aiv --decoders mask paired hybrid --stages credits1 credits credits3 --samples 41
bash run.sh aivprof --decoders hybrid8 --stages credits
common=(--weight-format mxfp2 --hidden-size 5120 --capacity 4096 --compare-w4 --transport hccl --max-error 0 --share --modes fused)
bash run.sh smoke "${common[@]}" --sizes 1 2 4 8 9 64 --patterns uniform hot sparse zero zero_hot mixed --variants auto mask hybrid8 mask3 --seeds 173
for order in "auto mask" "mask auto"; do
    read -r first second <<< "$order"
    bash run.sh perf "${common[@]}" --sizes 1 2 3 4 5 6 7 8 9 16 32 64 --patterns uniform --variants "$first" "$second" --seeds 991 1663 2357 --samples 31 --repeats 8
done
```

### 双流和串行

用种子 991、1663，M 为 2、4、8，分别构造均匀、热点和稀疏路由。18 组内双流 `auto` 的整层 P50 全部低于串行 `auto`，降幅中位数 3.71%。同一双流入口下，`auto` 相对 `mask` 的降幅中位数为 0.36%，15/18 组改善。前者衡量输入准备调度，后者衡量解码策略。这两个百分比不能相加，也不能推导双流比融合入口更快。

双流和串行本轮精度检查通过。此前的 W8 融合入口与双流入口严格比较存在差异。单卡复用同样的八组逻辑 rank 输入（种子 127，M=8），在路由专家计算前比较融合准备和独立 BF16 矩阵乘加动态量化。降维后 BF16 存储中有 23 个字节不同，量化后 98,304 个 FP8 字节中有 1 个不同，scale、共享输入、路由索引及门控均一致。该检查证明差异可在解码前出现，不能证明所有跨入口差异只有这一个原因。

```bash
bash run.sh perf --weight-format mxfp2 --hidden-size 5120 --capacity 4096 --compare-w4 --transport hccl --max-error 0 --share --sizes 2 4 8 --patterns uniform hot sparse --modes stream serial --variants mask auto --seeds 991 1663 --samples 21 --repeats 8
```

## 前一版的读表示例

同一张卡，32 个 AIV0 并行，每核 216 块，每块 256 × 256 个权重。这个工作量相当于 64 个本地路由专家各有一组 M 块。这里没有算共享专家、路由、通信和矩阵乘。AIC 在 credits 模式仅归还 L1 槽位。

### 先看搬多少

| 每块 | W4 | 自定义 MXFP2 |
| --- | ---: | ---: |
| MTE2 从全局内存读入 UB | 32 KiB | 16 KiB |
| 向量解码后产生 FP8 | 64 KiB | 64 KiB |
| MTE3 从 UB 写入 L1 | 64 KiB | 64 KiB |

整卡每次启动读入 216 或 108 MiB 的权重，展开后都向 L1 交付 432 MiB。这里按权重载荷计，不含 scale。Memory.csv 的 32 个活跃 AIV 合计还包含约 8 KiB 的辅助读取。写 L1 的量由指令参数和块数计算。

### 再看哪些流水同时工作

CANN 9.2.1 的 msprof op 实测。时长取单次 Task Duration，比例取 32 个活跃 AIV0 的中位数。AIV1 在该测试中提前返回。

| 方案 | 时长 µs | 读 MTE2 | 解码 Vector | 写 MTE3 |
| --- | ---: | ---: | ---: | ---: |
| W4 | 87.85 | 96.5% | 65.3% | 97.8% |
| MXFP2 mask | 95.96 | 93.1% | 95.9% | 95.2% |
| MXFP2 paired | 93.23 | 95.4% | 80.2% | 97.8% |

例如 95.9% 和 95.2% 可以同时成立。一块正在解码时，上一块可以写 L1。各列不能相加。流水占用率也不能直接当成峰值带宽利用率。用下面的分段实测确认哪一步值得改。

### 逐步加回工作

每核每块的增量耗时，单位 ns。四组独立地址轮换，每轮每张图回放四次。按 216 块和 108 块的启动耗时差除以 108，再取 35 轮中位数，以减小固定开销。每组独立测量。

| 启用部分 | W4 | mask | paired |
| --- | ---: | ---: | ---: |
| 只读入，含槽位复用同步 | 269.5 | 184.1 | 184.2 |
| 只解码 | 248.7 | 409.1 | 326.4 |
| 只写 L1 | 310.5 | 309.7 | 310.2 |
| 读入和解码 | 287.0 | 416.6 | 334.6 |
| 解码和写 L1 | 387.4 | 422.9 | 404.0 |
| 三段流水 | 389.5 | 428.3 | 414.0 |
| 三段加 AIC 槽位同步 | 389.2 | 428.4 | 414.4 |

新版一次处理两组 2 bit 编码，先加共同偏置再拆分成 E4M3。解码耗时减少约 20%，三段加同步减少约 3%。单独写 L1 的成本已接近新解码。只给新解码加回读取耗时增加约 8 ns，加回写入增加约 78 ns，值得继续研究向量计算与写 L1 的重叠。无 Cube 消费压力的槽位同步本身影响很小。上述结果不能直接推断真实 Cube 等待或跨卡通信比例。

### 检查整层

H=5120，路由宽度 1536，EP8，Top-12，均匀合成路由，融合输入准备。每颗种子取 31 轮最慢卡的 P50，再取三颗种子的中位数。每轮连续回放八次，单位 µs。

| 每卡 M | W4 | mask | paired |
| ---: | ---: | ---: | ---: |
| 1 | 87.19 | 86.99 | 86.48 |
| 8 | 138.95 | 139.45 | 137.15 |
| 32 | 160.36 | 159.10 | 164.38 |
| 64 | 174.92 | 172.20 | 172.44 |

融合入口同值 W8 对照通过。本轮 M=8 的三颗种子均改善，M=32 均回退。后续测试增加了交换图捕获顺序的对照。另一次跨入口严格对照在 M=8、种子 127 的 W8 stream 与 W8 fused 之间出现约 2.04e-5 的最大归一化行误差，未纳入上表。不能由此判定多流收益或真实模型量化损失。

### 复跑

加载 CANN 和 torch_npu，确认分配的卡空闲。前两条测试仅用一张卡。第三条使用八张卡。

```bash
bash run.sh aiv --decoders w4 mask paired --samples 35
bash run.sh aivprof --decoders paired --stages credits
bash run.sh perf --weight-format mxfp2 --hidden-size 5120 --capacity 4096 --compare-w4 --transport hccl --sizes 1 8 32 64 --patterns uniform --modes fused --variants mask paired --seeds 127 542 983 --samples 31 --repeats 8 --max-error 0 --share
```

第一条生成 results/aiv.json。第二条每次选一个方案、一个阶段，在 results/aivprof-* 下保留 OPPROF 数据和 summary.json。进入 OPPROF 目录，先看 OpBasicInfo.csv 的任务时长，再看 PipeUtilization.csv 的 aiv_vec_ratio、aiv_mte2_ratio、aiv_mte3_ratio。Memory.csv 核对数据量，MemoryUB.csv 看向量读写 UB 的带宽。汇总脚本按每个 block 中运行更久的 AIV 取样，适用于这里 AIV1 空闲的微测。原始导出含进程信息，跨环境只分享审核后的数字摘要。

微测在 eager 和回放后逐字节校验各核最后一块 UB 样本，未直接回读 L1。整层精度另行检查。只读测试保留了复用同一 UB 槽前的等待，去掉等待的早期试验出现过末块不一致，已舍弃。
