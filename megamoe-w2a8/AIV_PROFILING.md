# 读懂 950DT 上的 AIV0 性能

## H=5120 的权重流水和共享专家分核

每块有 256×256 个权重。W4 和自定义 MXFP2 从全局内存分别取 32 和 16 KiB，展开后都要从 UB 写 64 KiB 到 L1，再搬进 L0B。以旧版验证集的三个路由种子 991、1663、2357 为例，M=2 时每次取八卡中活跃专家最多的那张，三次的中位数是 28 个。每个活跃路由专家有 3×1536² 个权重，另有每 32 个值一个字节的 scale。共享专家始终为 W8，两个投影始终为 BF16。

| 权重和 scale 逻辑读取量，MiB | W4 | MXFP2 |
| --- | ---: | ---: |
| 28 个路由专家裸权重 | 94.50 | 47.25 |
| 路由 scale | 5.91 | 5.91 |
| 共享专家和 scale | 77.34 | 77.34 |
| 下投影和上投影 | 30 | 30 |
| 合计 | 207.75 | 160.50 |

这里减少了 22.7%。实际 HBM 流量还受缓存、激活与跨卡传输影响。以上估算只用来解释量级。

### 去掉循环读取的对照

950DT、CANN 9.2.1，单卡 32 个 AIV0，4 组输入，41 轮，按每核 36 和 90 块的差分取中位数。单位 ns/块。

| 路径 | 只读 | 只解码 | 只写 L1 | 解码和写 L1 | credits | credits_resident | l0 | l0_resident |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| W4 | 272.42 | 248.78 | 309.15 | 387.54 | 387.61 | 386.42 | 388.94 | 384.82 |
| paired | 184.19 | 324.40 | 310.77 | 403.57 | 415.23 | 403.49 | 413.13 | 405.06 |
| hybrid8 | 185.94 | 250.18 | 310.68 | 405.96 | 413.68 | 403.54 | 415.92 | 404.69 |

- `credits` 有读、解码、写 L1 及握手，AIC 立即归还槽位。新增的 `l0` 在归还前执行 64 KiB 的 L1B → L0B。两者都没有 MMAD 或跨卡通信。
- `_resident` 仅在开始时填满各压缩槽。保留原来的轮转和信号，循环中不再从 GM 读取。它会重复使用权重，只能用于隔离测量。每个核最终抽查一块 UB 结果，逐字节对齐独立参考。
- `msprof op` 在 90 块下测得每核 MTE1 指令数中位数从 2 变成 92。`l0` 中 W4、paired、hybrid8 的 GM 读取计数为 92,168、46,088、46,088 KiB。`hybrid8` 的 `l0_resident` 仅为 1,544 KiB。MTE3 在三条 `credits` 路径上的占比分别为 94.89%、95.92%、95.72%。流水可重叠，占比可能包含等待。
- 即使拿掉循环读取，`hybrid8` 在 L0B 对照中也只省了 11.23 ns/块，仍慢于常规 W4。单独读取节约约 86 ns，绝大部分被其余流水覆盖。仅凭占比无法把差异归因于某一种 UB bank 冲突。
- 单独回放 EP8 主核时，M=2、三颗旧种子下 W4、paired、hybrid8 的 P50 中位数分别为 83.63、82.87、83.59 µs。主核包含共享专家和通信，省略输入准备与输出投影。跨图插桩会改变调度，不能将各段中位数相加当作端到端结果。

### 共享第二层的调度

`balance` 沿用 `paired` 的码本、布局、AIV0 和路由任务归属。每个域有 16 个核，第一层共享专家有 20 个任务，0～3 号核已经各做两份。第二层共享专家有 10 个任务，交给 6～15 号核。AIC 和 AIV1 同时采用这个分配，空卡没有共享任务。CPU 测试遍历每卡 0～64 个活跃专家以及各个行数边界，校验任务所有权、路由顺序、FIX 收发和最忙核块数。

理论块数只用于筛选。M=2 的旧种子测试中，最忙核块数中位数从 150 降为 136，三组实测延迟均未下降，仍用 `paired`。换五颗种子双向交换 `auto` 和 `balance` 的捕获位置，M=5～8 的 20 个同路由比较中 17 个 P50 下降。

### 独立种子整层复测

融合入口，EP8，合成均匀路由，五颗独立种子 1069、1801、3781、5827、9013。每次计时连续回放 10 次取均值，每轮按最慢卡统计，41 轮。每个 M、种子先平均两个捕获顺序的 P50 或 P95，再跨种子取中位数。表中为 P50，单位 µs。

| 每卡 M | W4 | 原 paired | 新 auto | 实际模板 |
| ---: | ---: | ---: | ---: | --- |
| 2 | 95.19 | 93.69 | 93.97 | paired |
| 4 | 112.86 | 111.00 | 111.31 | paired |
| 5 | 117.82 | 115.86 | 115.47 | balance |
| 6 | 125.59 | 123.44 | 123.22 | balance |
| 7 | 130.52 | 128.50 | 126.00 | balance |
| 8 | 133.05 | 131.10 | 130.93 | balance |

对 M=5～8 的 20 个同路由案例分别计算降幅，再取中位数。相对 W4，P50 下降 1.825%（20/20），P95 下降 1.795%（18/20）。相对原 paired，P50 下降 0.241%（14/20），P95 下降 0.266%（12/20）。M=6、8 的配对 P50 降幅中位数接近零。M=2、4 两个标签的实现完全相同，仍有数百纳秒的测量偏差。这个优化的额外收益很小，不能保证每个批次都更快。旧版 102 µs 与这轮使用不同的测量样本，不能跨轮相减当作提速。

M=1、2、4、5、6、7、8、9 与均匀、热点、稀疏、空卡、空卡收热点、混合行数组合，48 个场景都通过。240 组输出和计数检查及 16 组投影检查均通过。每次性能测试还检查更换输入后的图回放及计时后的结果。同值 W8 参考用于验证执行精度，真实模型量化损失需要另行评估。

### 复测命令

先确认机器空闲并加载 CANN 环境。在本目录运行以下命令。单卡 PMU 与八卡图回放分开。每次 `aivprof` 只选一个解码器和阶段，可切换到 `l0_resident` 检查读量。调优参考 [CANN 上板性能采集](https://gitcode.com/cann/cannbot-skills/blob/master/ops/ops-profiling/SKILL.md) 和 [通算瓶颈诊断](https://gitcode.com/cann/cannbot-skills/blob/master/ops/ascendc-perf-optimize/references/comm-compute/bound_diagnosis.md)。

```bash
bash run.sh cpu
W2_PROBE_MODEL_HIDDEN=5120 W2_PROBE_VARIANTS=balance bash run.sh compile
bash run.sh aiv --decoders w4 paired hybrid8 --short 36 --long 90 --samples 41 \
  --stages read decode write decode_write credits credits_resident l0 l0_resident
bash run.sh aivprof --decoders hybrid8 --stages l0 --short 36 --long 90

args=(--weight-format mxfp2 --hidden-size 5120 --capacity 4096 --compare-w4
      --transport hccl --max-error 0 --share --modes fused)
bash run.sh smoke "${args[@]}" --sizes 1 2 4 5 6 7 8 9 --seeds 5297 \
  --patterns uniform hot sparse zero zero_hot mixed --variants auto paired
perf=(--sizes 2 4 5 6 7 8 --seeds 1069 1801 3781 5827 9013
      --patterns uniform --samples 41 --repeats 10)
bash run.sh perf "${args[@]}" "${perf[@]}" --variants auto paired --output results/finalA.json
bash run.sh perf "${args[@]}" "${perf[@]}" --variants paired auto --output results/finalB.json
```

## 上一版 H=5120 复测（f8d0c99）

当时的默认策略只改一段。自定义 MXFP2 在 H=5120、每卡 M=2～8 时，`auto` 选择 `paired`。M=1 和 M=9～64 仍用 `mask`。H=3072、INT2、空卡和更大批次保持原策略。可用 `w2_variant='mask'` 复现旧的小批量路径。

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

## H=5120、M=2 的分核与升维复测

950DT，EP8，HCCL，Top-12，每卡 2 行。每个种子交替顺序测 41 轮，每轮连续回放 10 次，取八卡最慢值。每个种子先平均两种捕获顺序的分位数，再对 12 颗种子取中位数。单位为 µs。合成输入和数值等价的路由权重，门控和 TopK 由外部给定，包含路由搬运和分发，不含路由网络。

| 融合入口整层 | P50 | P95 |
| --- | ---: | ---: |
| W8A8 | 103.28 | 108.04 |
| W4A8 | 94.97 | 97.22 |
| MXFP2 paired | 93.28 | 96.88 |
| MXFP2 front3 | 90.58 | 95.09 |
| MXFP2 front2，默认 | 89.75 | 93.37 |

front2 对 W4 和 paired 各 12/12 个种子 P50 更低，逐种子降幅中位数分别为 4.28% 和 2.97%。每域前两轮把路由专家第一层留给共享第一层工作较少的 12 核，随后恢复到 16 核。以最初 5 个种子单独回放主核时，paired 为 78.50、front2 为 75.13。优化前单独控制升维分块并做双向整层比较，K512 改为 K256 并提前预取后，5/5 种子 P50 更低，配对降幅中位数为 0.62%。最终各格式都使用这个升维实现。

旧 paired 保持每卡 24 个活跃路由专家时，本地、均匀跨卡和环形跨卡分别为 91.31、91.17、91.06 µs。每卡仍有 24 条路由，改为 12 个活跃专家时分别为 78.60、78.89、78.72 µs。固定负载下改变目的卡带来的差异较小。实验仍执行元数据交换、同步和归约，不能用两组相减得到通信总耗时。

### 新权重布局对照

相同 36/90 块差分，41 轮，单位 ns/块。l0 路径完整执行 64 KiB 的 L1B 到 L0B 搬运，无 MMAD 或通信。

| 解码 | 仅解码 | credits | l0 |
| --- | ---: | ---: | ---: |
| W4 | 248.46 | 388.85 | 388.85 |
| paired | 325.92 | 413.92 | 413.97 |
| hybrid8 | 250.32 | 416.33 | 415.69 |
| mul4 | 252.49 | 395.47 | 396.47 |
| twice4 | 256.23 | 395.32 | 395.29 |

在早期 5 个种子上，twice4 相对原 auto 在 M=16、32 的整层 P50 配对降幅中位数分别为 1.08%、0.81%，各胜 5/5。M=2 增加 0.45%，保持显式选择。单卡 msprof op 测试每核 90 块，W4 和 MXFP2 的 GM 读计数约 90 和 45 MiB。hybrid8、twice4、W4 的活跃 AIV 时长中位数依次为 39.22、37.40、37.27 µs，MTE3 占比都在 95% 左右。搬运、向量和等待重叠，不能相加。

## 双 AIV 供给带宽对照

在宿主机使用同一把锁。以下脚本尝试锁住 `/tmp/npu241.lock`，两次检查 8 张卡都空闲，然后执行前台命令。竞争锁或卡忙时返回 75。启动测试的其他终端也要遵守这个约定。若使用容器，将 `docker exec` 和完整的前台命令作为脚本参数，不要在容器内部各自锁住私有的 /tmp。可通过 `NPU_EP8_LOCK` 指定同一个共享路径。

```bash
bash tests/with_idle_ep8.sh bash run.sh aiv --decoders paired --short 36 --long 90 --samples 41 \
  --stages l0 dual_credits dual_l0 dual_small half72 half80 half88 half88_credits
bash tests/with_idle_ep8.sh bash run.sh aivprof --decoders paired --stages half88 --short 36 --long 90
```

每次测量每个 AIC 接收的总块数相同。以一个完整的 256×256 权重块为单位，含搬运、解码和 L1B 三槽握手。除两个 credits 对照外，AIC 执行 64 KiB L1B 到 L0B 拷贝。各模式都不执行 MMAD、FIX、专家通信或门控。逐字节校验的是两路最后的 UB 采样，完整 GEMM 结果仍需整层验证。

| 阶段 | AIV0 / AIV1 的分工 | MXFP2 的 AIV1 额外 UB | AIC |
| --- | --- | ---: | --- |
| l0 | 仅 AIV0 供给 | 0 | 搬入 L0B |
| dual_credits | 分别处理偶数和奇数 K 块 | 176 KiB | 立即还槽 |
| dual_l0 | 同上，每侧 3 个压缩槽、2 个输出槽 | 176 KiB | 搬入 L0B |
| dual_small | AIV1 改为 1 个压缩槽、1 个输出槽 | 80 KiB | 搬入 L0B |
| half72 | 每块各处理 K128，AIV1 有 1 个压缩槽和 2 个输出槽 | 72 KiB | 搬入 L0B |
| half80 | 同上，AIV1 有 2 个压缩槽 | 80 KiB | 搬入 L0B |
| half88 | 同上，AIV1 有 3 个压缩槽 | 88 KiB | 搬入 L0B |
| half88_credits | 同 half88 | 88 KiB | 立即还槽 |

交替整块时槽号为 `i % 3`，生产者为 `i % 2`。AIC 用完第 i 块，必须把槽还给第 i+3 块的生产者。每块各写一半时，AIC 需要两份就绪通知并分别归还。半块实验仅允许原始 striped W2。双路的计数器汇总包含 64 个 AIV，不能只取每核最忙的一路。

真实 SiTUGLU 小批量路径还要为 AIV1 留出通信、FIX 和归约空间。当前 paired 的 16 个回传槽之后约余 74 KiB。将回传减到 8 槽、关闭激活查表，按 256 B 对齐从 162304 开始放 3×8 KiB 压缩块和 2×32 KiB 展开块，结束地址 252416，低于 262112 的哨兵位置。这是下一步的空间预算。实际接入需独立验证减少回传槽的代价，避免 AIV1 等待由自己负责推进的 GEMM 或通信。
