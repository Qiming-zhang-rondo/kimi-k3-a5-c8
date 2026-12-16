# 常规 MegaMoE Decode 的单卡定位与 EP8 复测

适用于 GLM-4.5 专家形状，H=5120、I=1536、Top-8、160 个路由专家、1 个 W8 共享专家。这里只讨论常规路径，输入不经过 M2 投影。权重接入见 [REGULAR_AIV0.md](REGULAR_AIV0.md)。

**现有整层基准保留 `twice4`。候选 `zip4`、`zipi`、`zipflow`、融合输入准备和调度改动均需显式启用。** 上次 EP8 整层 P50 的 W2 相对 W4 降幅为 −0.90%，另 5 颗种子为 −0.83%。新版单卡本地整层的 21 组均匀路由中，zipflow 的 P50 耗时相对 W4 降低 11.83%（配对中位数）。新版 EP8 尚未实测。

## 单卡新增对照

### 只改 UB 排布

`zipi` 与 `zip4` 共用 `layout="zip4"` 和 K32 scale。两个 64 KiB 的 NZ 槽原先前后相接，现在每 256 字节交错一次。AIV0 每次写一条向量后跨过另一个槽。MTE3 读 256 字节、跳 256 字节，在 L1B 中还原连续的 64 KiB。三个 16 KiB 压缩槽、两个展开槽共占 176 KiB，L1 容量和事件协议不变。已经打包为 `zip4` 的模型只需改 `w2_variant="zipi"`。

| 950DT 单卡筛选，P50 ns/块 | 解码并写 L1 | 完整 B 供给到 L0 |
|---|---:|---:|
| W4A8 | 387.84 | 388.84 |
| W2 zip4 | 387.59 | 389.57 |
| W2 只将搬运粒度改为 256 B | 387.62 | 388.95 |
| W2 按 512 B 交错 | 387.44 | 389.08 |
| W2 按 256 B 交错，zipi | 327.79 | 335.77 |

单卡 32 个 AIV0，72/180 块，72 个样本，5 次回放。每块仍写完整 64 KiB。另一轮 36/90 块，48 个样本，zip4 和 zipi 分别为 389.79 和 335.01 ns。两次都能复现降幅。搬运粒度对照说明排布起关键作用。探针只覆盖权重生产、握手和 L0 读取，不含 MMAD、共享专家和 AIV1 工作，不能直接外推整层降幅。

`zipflow` 在 `zipi` 上再调整 AIV1。每个路由块轮换首行所属核，仅持有有效行的核发布分发完成，AIC 按实际参与核数等待。回传使用相同的行归属，最多 64 个路由块且没有环形复用时，用位图跳过空块。进度计数改用单个分片。它是独立实验，默认路径没有切换。EP8 的空卡、热点和稀疏路由需要另测。

### 单卡本地整层

`localmoe` 只需一张已分配的空闲 NPU。在单卡可见环境中运行，默认设备号 0 指该进程的逻辑设备。它使用 20 个本地路由专家、Top-8、一个共享专家，包含 BF16 输入量化、路由复制、本地 Dispatch、两段 GEMM、SwiGLU 和 Combine。每组固定输入和等值权重，使用独立准备的 W8 路径核对 BF16 输出和路由计数。更新输入、还原输入后各回放检查，轮换捕图和计时顺序。无 HCCL 初始化，不能测跨卡等待、EP8 最慢卡或模型量化误差。

```bash
bash run.sh localmoe --variants w4 zip4 zipi zipflow --sizes 2 4 8 1 3 5 6 7 \
  --patterns uniform --seeds 9013 1423 6301 --samples 36 --repeats 7 --output results/ep1.json
bash run.sh aiv --decoders w4 zip4 zipi --stages decode decode_write credits l0 l0_resident \
  --short 36 --long 90 --samples 60 --repeats 5 --banks 4 --output results/zipi.json
bash run.sh aivprof --decoders zipi --stages l0 --short 36 --long 90
```

首次接入需先加载 CANN 环境。单卡打点另建临时目录，避免在正式计时版插入同步。每个模式只记录一次图回放内的事件，每个样本校验输出和各核处理的 tile 数。

```bash
work=$(mktemp -d)
for mode in edges fc2; do
  python3 tests/regular_trace_build.py "$work/$mode" --mode "$mode"
  bash "$work/$mode/run.sh" localcycles --sizes 2 4 8 --patterns uniform \
    --seeds 9013 1423 --samples 7 --output "$PWD/results/local-$mode.json"
done
```

`edges` 采样路由 FC1，`fc2` 采样第二个路由 FC2 任务。用 `meta.trace.slots` 对照 `records[].runs[].cores` 的 32 个槽。只取 index 非零的样本，分别计算 `consumer_wait - consumer_control` 和 `producer_wait - producer_control`，单位为 SYS_CNT ticks。两个方向用不同核采样，保留负抖动，不可把差值直接累加为延迟。

### 单卡本地整层结果

代码版本 `67fcb5b`，950DT，CANN 9.2.1。M=1～8 各测种子 9013、1423 和 6301，均匀路由，融合输入准备。各组轮换 4 个变体的捕图和回放顺序，每组 36 个样本，每个样本回放 7 次。96 个变体与输入组合都通过了等值 W8 参考的逐元素输出和路由计数校验。

**M=2～8 的 21 组中，zipi 对同轮 W4 的 P50 耗时降幅中位数为 11.55%，zipflow 为 11.83%。** zipflow 的 P95 降幅中位数为 11.66%，21 组的 P50 降幅范围是 11.06%～12.70%。下表左侧是各 M 的三个 P50 的中位数。最后一列先在每组输入内算 1 − zipflow / W4，再取中位数。

| 每卡 M | W4A8 µs | zip4 µs | zipi µs | zipflow µs | zipflow 相对 W4 降幅 |
|---:|---:|---:|---:|---:|---:|
| 1 | 60.57 | 59.42 | 55.17 | 53.70 | 11.30% |
| 2 | 88.51 | 87.39 | 78.30 | 77.65 | 12.27% |
| 3 | 91.14 | 89.93 | 80.57 | 80.59 | 11.63% |
| 4 | 106.47 | 105.10 | 94.46 | 92.95 | 12.60% |
| 5 | 111.77 | 110.65 | 98.94 | 98.99 | 11.76% |
| 6 | 111.96 | 110.90 | 99.09 | 99.37 | 11.18% |
| 7 | 114.36 | 113.07 | 100.93 | 100.66 | 11.76% |
| 8 | 114.39 | 113.13 | 100.96 | 100.86 | 11.83% |

单卡收益主要来自交错写入。单独比较 zipflow 和 zipi，zipflow 在 21 组中赢了 14 组，配对降幅中位数只有 0.11%。M=6 时 zipi 略快。优先对照二者在 EP8 的最慢卡表现。另一个隔离构建给 W4 的 NZ 缓冲区也加了同样的 256 B 交错，M=2、4、8、两颗种子，zipflow 相对该 W4 的 P50 降幅中位数为均匀路由 10.90%、热点路由 9.83%。这组结果只作对照，主线 W4 未改动。

主线 W4 对照下，额外的热点路由 6 组和固定激活专家数 16 组中，zipflow 的 P50 降幅中位数分别是 10.51% 和 11.70%。另一次均匀路由消融中，zipflow 对同轮 W4 降低 11.48%。尝试给输入或共享权重增加缓存提示、提前搬入 B，均未稳定优于 zipflow，没有合入这些额外改动。

### 等待方向

单独生成 `edges` 和 `fc2` 两个打点版本，M=2、4、8，种子 9013 和 1423，每组 7 个回放。每个方向、每种配置共 672 个采样点。下表给出扣除同队列控制开销后的中位数。

| 单卡 SYS_CNT ticks | W4A8 | zip4 | zipi | zipflow |
|---|---:|---:|---:|---:|
| FC1，Cube 等待 B Full | 129.5 | 130 | 49 | 47 |
| FC2，Cube 等待 B Full | 129 | 131 | 37 | 41.5 |
| FC1，AIV0 等待 B Empty | 0 | 0 | 0 | 0 |
| FC2，AIV0 等待 B Empty | 0 | 0 | 0 | 0 |

这批单卡 Decode 采样中，Cube 等待权重的时间明显缩短，仍有等待。不能由此判定每个 tile 或所有 EP8 负载的瓶颈。

正式版单卡探针复测 36/90 块，60 个样本。zip4 → zipi 单解码为 253.39 → 252.16 ns/块，解码加写 L1 为 388.42 → 328.20 ns/块，含握手和 L0 为 389.47 → 335.65 ns/块。15 组探针的 UB 样本都与参考一致。`msprof op` 的 90 块 L0 探针显示两版 GM 读取均为 46,096 KiB，MTE3 指令数中位数均为 93，任务时长从 39.17 降到 34.32 µs。向量存储冲突比从 4.67% 升到 7.32%，不能将收益简单归因于减少了这类冲突。

### 增大本地 M

下面是 EP1 的较大批量测试，输入准备单独执行，仍计入整层图回放。每档两颗种子，24 个样本，每个样本回放 4 次。这里只改变本地 token 数，未模拟跨卡 Prefill。

| M | W4A8 µs | zipi µs | zipflow µs | zipflow 相对 W4 降幅 |
|---:|---:|---:|---:|---:|
| 16 | 120.79 | 107.82 | 107.58 | 10.93% |
| 32 | 123.06 | 110.31 | 110.52 | 10.19% |
| 64 | 126.35 | 114.17 | 114.73 | 9.20% |
| 128 | 134.40 | 129.26 | 129.26 | 3.83% |
| 256 | 182.49 | 182.07 | 182.28 | 0.11% |

zipflow 的权重等待方向随本地 M 增大而反转。每格为两颗种子、每组 5 次回放的 160 个采样中位数，单位 SYS_CNT ticks。

| M | FC1 Cube 等权重 | FC1 AIV0 等空槽 | FC2 Cube 等权重 | FC2 AIV0 等空槽 |
|---:|---:|---:|---:|---:|
| 16 | 45 | 0 | 45 | 0 |
| 64 | 1 | 0 | 9 | 0 |
| 128 | 0 | 12.5 | 1 | 1 |
| 256 | 0 | 199 | 1 | 202 |

M=64 的 W4 在 FC1 和 FC2 仍分别等待 111.5 和 102 ticks，W2 已接近消除这部分等待。到 M=256，W4 的 AIV0 也分别等了 182 和 185 ticks。两边的 Cube 都很少等 B，继续加快 B 供给的潜力较小。还需分开检查 L1 到 L0 的读取、矩阵计算和后处理，才能判断哪段限制消费速度。

```bash
bash run.sh localmoe --variants w4 zip4 zipi zipflow --prepare separate \
  --sizes 16 32 64 128 256 --patterns uniform --seeds 9013 1423 \
  --samples 24 --repeats 4 --output results/ep1-large.json
# 使用前面单卡打点步骤生成的两个目录
for mode in edges fc2; do
  bash "$work/$mode/run.sh" localcycles --variants w4 zipi zipflow --prepare separate \
    --sizes 16 64 128 256 --patterns uniform --seeds 9013 1423 \
    --samples 5 --output "$PWD/results/local-large-$mode.json"
done
```

## 初始版本的等待方向

既有 EP8 打点中，FC1 的 AIC 等 B Full 为 134 ticks，AIV0 等 B Empty 为 0 ticks，见[设备实测](REGULAR_AIV0.md#设备实测与瓶颈)。在这些采样点，Cube 一侧需要等权重。单卡再把这段拆开，确认哪些工作会拖慢供给。

| 950DT 单卡，每块 P50，ns | W4 | W2 twice4 |
|---|---:|---:|
| 只读压缩权重，首轮 | 272.42 | 182.45 |
| 只解码 | 248.67 | 256.62 |
| 只写 64 KiB 到 L1 | 309.32 | 309.32 |
| 解码并写入 L1 | 387.46 | 391.46 |
| 同上，解码量减 25%，仍写 64 KiB | 368.16 | 372.56 |
| 同上，完整解码，只写 48 KiB | 309.78 | 312.65 |
| 读、解码、写、回收空槽并读入 L0 | 388.50 | 395.08 |
| 输入预驻 UB，同样握手并读入 L0 | 385.88 | 391.99 |

每块 256×256，32 个 AIV0 并行。以 90 和 36 块的时间差除以 54，48 个配对样本。反向调换解码器、阶段顺序，改为 180 和 72 块时，L0 路径仍为 388.66 和 395.17 ns。探针没有 MMAD、AIV1 的通信和专家调度。各行是独立对照，不能累加。

- **主要耗时来自解码和 UB→L1 写出的重叠效率。** W2 去掉循环内的 GM 读取只省 3.09 ns。解码量减 25% 省 18.90 ns，写出量减 25% 省 78.81 ns。完整解码写 32 KiB 为 265.06 ns，降至 16 KiB 为 264.07 ns。这时继续减写几乎无效。
- **W2 与 W4 的小差距出现在解码和写出并行时。** 两者单独写入耗时相当，W2 单独解码慢 7.95 ns，解码加写出慢 4.00 ns。在 `msprof op` 的 90 块 L0 探针中，W4/W2 的 GM 读量为 92,172/46,096 KiB，32 个活跃 AIV 的 MTE3 时间占比中位数为 94.14%/94.59%，向量占比为 62.49%/63.65%。这些流水可以重叠，利用率不能相加，也无法仅据此判定 UB 冲突或 Cube 算力饱和。
- **减量只用于定位。** `vector25/50/75` 预填完整 NZ 槽，再刷新对应比例的向量。W2 刷新两个半块各自的前缀。`copy25/50/75` 只减少写入 L1 的 burst 数。末尾检查的是 UB 样本。推理必须写完整权重。单 AIV 将同一块分两次提前写出的试验约 398 ns，未超过同轮 `twice4` 的 396 ns。

## 针对 W2 的候选解码器 zip4

`twice4` 将一个压缩字节解出的四个权重分到相距 32 KiB 的两对位置。为了连续写出，AIV0 在 UB 中扫描两次。`zip4` 在加载模型时把配对距离缩到 256 字节。AIV0 只扫一遍，每次并行载入 4 组 128 字节，每组复用同一个寄存器，连续写出两个 256 字节向量。GM 中仍是 16 KiB，L1 中仍是 64 KiB。码本、K32 scale、MXFP8 激活、Cube 计算以及 AIV1 的通信职责均保持不变。

| 单卡，含 L0 和握手，ns/块 | W4 | twice4 | zip4 |
|---|---:|---:|---:|
| 36/90 块，40 样本，候选筛选 | 388.93 | 394.94 | 388.51 |
| 72/180 块，72 样本，逆序复测 | 389.24 | 395.40 | 388.94 |
| 36/90 块，64 样本，接入后复测 | 389.25 | 396.38 | 389.14 |

三轮对照中，`zip4` 比 `twice4` 少 1.6%～1.8%，与 W4 的差距小于 0.2%。最后一轮 P95 分别为 W4 390.54、twice4 397.59、zip4 390.61 ns。21 组单卡阶段的 eager 和图回放 UB 样本逐字节一致。这只是 B 供给路径的结果。

单卡 `msprof op` 对应的 90 块 L0 探针显示，`twice4` 和 `zip4` 的 GM 读量都为 46,096 KiB。向量 UB 读带宽从 137.83 降至 70.11 GB/s，向量存储冲突比例从 8.85% 降至 4.67%，与少扫一遍 UB 的改动一致。MTE3 时间占比仍为 94.69%。测量无法将 7.24 ns 的收益精确拆分给每个硬件事件。

从原始行主序码为 **两层** 重新打包。调用 `dg.transform_w2a8_weights((q1, sf1), (q2, sf2), weight_format="mxfp2", layout="zip4")`，再把 [forward 示例](REGULAR_AIV0.md#接入模型) 中的变体改为 `w2_variant="zip4"`。权重物理形状为 [E,N/256,K/256,128,128]。禁止把 `mul` 的 [64,256] 尾维直接 reshape 成 [128,128]，两者字节顺序不同。仅用于常规 MXFP2 路径。已有 `mul` 权重可继续使用 `twice4`。

## 输入准备融合

旧路径先把 BF16 动态量化为 MXFP8，再分别复制路由索引和权重。新 Ascend C 内核在一次启动中分工，量化核每个处理 2048 个元素，奇数行剩余的 1024 个元素单独处理，另一个 AIV 复制所有 Top-8 路由。共享和路由专家共用量化结果。路由打分和 Top-K 选择仍由上游完成。

| 每卡 M | 原版，µs | 融合，µs | 节省，µs |
|---:|---:|---:|---:|
| 2 | 4.570 | 1.200 | 3.370 |
| 4 | 3.910 | 1.241 | 2.669 |
| 8 | 3.731 | 1.504 | 2.227 |

只测输入准备。每张图连续调用 32 次，5 次回放，48 个样本，表中为每次调用的 P50。M=2～8 各档 P50 差的中位数为 2.669 µs。改为种子 127、逆序遍历、图内 16 次时为 2.698 µs。每档 34 次四输出逐字节检查均通过，覆盖零值、边界值、非有限数和改输入回放。

**每张图只调用一次时，融合版反而慢 0.117 µs**，两版都在约 15 µs 的量级。图内连续调用显示设备吞吐潜力，单独回放还包含发射间隔。两种数字都不能直接从整层延迟中扣除。W2、W4、W8 都可使用这项优化。

在 [forward 示例](REGULAR_AIV0.md#接入模型) 的输入准备处，可用以下调用替换原有三个操作。仅在 M=1～8、同一张卡、连续普通布局的 BF16 输入 [M,5120]、int64 路由索引和 FP32 路由权重 [M,8] 上启用。输入 x 和四个输出需 32 字节对齐，输出不得与输入或其他输出重叠。使用对应的 SymmBuffer 视图，量化输出为 E4M3，K32 scale 两个指数合成一个 int16。M=0 跳过准备并照常参与通信。其他形状继续用旧路径。

```python
dg._C._regular_prepare_into(x, ids, gates, buf.x[:m], buf.x_sf[:m],
                            buf.topk_idx[:m], buf.topk_weights[:m])
```

## 如何复现单卡数据

在只映射一张空闲 NPU 的 CANN 环境中，从组件根目录执行。进程内可见的卡号为 0。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash run.sh regularprep --inner 1 --samples 40 --repeats 32 --output results/single.json
bash run.sh regularprep --inner 32 --samples 48 --repeats 5 --output results/inner32.json
bash run.sh aiv --decoders w4 twice4 --short 36 --long 90 --samples 48 --repeats 5 --banks 4 \
  --stages read decode write vector25 vector50 vector75 copy25 copy50 copy75 decode_write credits l0 l0_resident
bash run.sh aiv --decoders w4 twice4 zip4 --short 36 --long 90 --samples 64 --repeats 5 --banks 4 \
  --stages read decode write decode_write credits l0 l0_resident --output results/zip4.json
for fmt in w4 twice4 zip4; do
  bash run.sh aivprof --decoders "$fmt" --stages l0 --short 36 --long 90
done
```

## EP8 复测

确认已获独占 EP8，八张卡都能初始化。宿主机上加载 CANN 后执行下列命令。空闲检查只能识别设备进程，不能排除其他容器独占映射。

```bash
bash tests/with_idle_ep8.sh bash tests/regular_bound_ep8.sh --schedules
```

在独占容器中可直接用 `bash tests/regular_bound_ep8.sh --schedules`。只对比 `twice4`、`zip4`、`zipi`、`zipflow` 及其输入融合收益时省略 `--schedules`。用 `--reverse` 替代 `--schedules` 可按相反顺序复测六组。脚本自行启动 8 个进程。不要外套 torchrun。

1. 先测 default（twice4）、zip4、zipi 和 zipflow，再分别建立两个独立源码副本。两个副本只变更 W2 twice4 的前两轮路由 FC1 调度。`stable2` 保持每核任务量，优先让没有共享 FC1 的核推进连续任务。`front2` 前两轮每个域只用这 10 个核，然后恢复 16 核。两者均未切换主线默认值。
2. 每版先做 32 组精度测试，覆盖 M=1～8 的均匀、热点、稀疏和空卡路由。然后在同一批输入上交替测试融合和原版。每个 M 随种子交换先测版本。W2/W4/W8 使用相同准备方式，独立参考始终使用原版输入准备和等值 W8。每档 5 颗种子，6 种捕图顺序，每组 36 个样本，每个样本取 7 次回放的平均值再取 EP8 最大值。
3. 在 `results/regular-bound-*/` 查看 `*.summary.json`。M=1 单独保存在原始数据中，汇总为 M=2～8 的 35 组。先看 `overall.fused_vs_separate.w2.P50.saved_us` 判断融合真实收益，再看 `overall.P50_reduction_vs_W4_pct` 和 `overall.P95_reduction_vs_W4_pct` 判断相对收益。正数表示 W2 更快。`overall.separate` 给出同轮旧准备路径的结果。各调度独立构建计时，对照同轮 W4 并检查其漂移。
4. 留存各版的 `*.share.json.gz` 和 `*.summary.json`，注明 Git、CANN、torch_npu 版本。任何精度异常、超时或缺样都不能作为性能结论。

### 单独复查 AIV0 和 Cube 的等待方向

在空闲 EP8 上单独执行下列命令。脚本构建三个带打点的隔离副本，各跑 `twice4`、`zip4`、`zipi`、`zipflow` 对 W4，M=2、4、8，3 颗种子，每组 9 次回放。

```bash
bash tests/with_idle_ep8.sh bash tests/regular_bound_ep8.sh --cycles
```

查看 `window` 的权重发射间隔和路由计算窗口，再看 `edges` 的 FC1 和 `fc2` 的 FC2 握手。AIC 等 B Full 表示等权重到位，AIV0 等 B Empty 表示等空槽。计数为 SYS_CNT ticks，不能直接与单卡 ns 或正式整层延迟相加。若各版等待与 W4 接近，继续对照最慢 rank 的 metadata、调度和收尾时长。
