# 六路 W2A8 MegaMoE Decode

优先复测 `zipahead`。这是常规 SwiGLU 专家布局的可选路径，H=5120、I=1536、Top-8，每卡 20 个路由专家和 1 个共享专家。EP1 仅有本地 20 个专家，EP8 全局有 160 个。模型没有额外的降维、升维。保留现有自动选择和单路 `zipflow`。

## 单卡整层结果

昇腾 950DT，CANN 9.2.1，均匀路由，种子 9013、1423。每个配置用 24 个样本，每个样本回放 5 次。轮换图捕获和计时顺序。整层覆盖 BF16 输入量化、已有 Top-8 路由的复制、本地分发、两层专家矩阵乘、SwiGLU、共享专家和合并。路由器打分、Top-K 选择、加载时打包、跨卡通信和模型其余层不在计时内。

| 每卡输入 M | W4A8 原版 | W4A8 六路 | W2 单路 zipflow | W2 六路 zipbits | W2 六路 zipahead | W2 六路 zipa8 |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 89.36 | 71.77 | 78.88 | 63.12 | 63.13 | 63.05 |
| 4 | 104.83 | 83.96 | 92.35 | 72.32 | 71.93 | 72.10 |
| 8 | 115.53 | 94.89 | 102.69 | 81.25 | 81.08 | 81.07 |

上表是两颗种子各自 P50 的中位数，单位 µs。下表先按相同 M、种子和路由计算 `100 × (1 − 候选耗时 / 对照耗时)`，再对 6 个百分数取中位数。每个对照均从**同一份**随机 MXFP2 权重生成。W4 与 W8 只使用等值的四个数，便于验证精度。

| zipahead 相比 | P50 耗时降幅 | P95 耗时降幅 | P50 更快组数 |
|---|---:|---:|---:|
| W4A8 原版 | 29.82% | 29.50% | 6/6 |
| W4A8 六路 | 14.20% | 13.99% | 6/6 |
| W2 单路 zipflow | 21.05% | 21.34% | 6/6 |
| W2 六路 zipbits | 0.32% | −0.01% | 5/6 |

只看位运算加六路的 `zipbits`，对单路 P50 已经降低 20.84%。跨组预取和增加缓冲的增量很小。把激活查表从六次改为三次后，`zipa8` 相比 `zipahead` 的 P50 中位数增加 0.13%，仅 2/6 组更快。两项微小差异均需要更多重复测量。[完整 6 组配对样本](../evidence/w2-six/ovD.json)包含每次计时、路由分布、误差和源码指纹。中途停止的 M=1 探索轮未计入。

精度对照使用从原始 2 位码独立展开的等值 W8。每个候选每组做 20 次检查，覆盖 eager、输入与路由变化、恢复和计时回放。专家计数相符，回放与本候选 eager 逐元素相符。W2 六路对 W8 存在 BF16 差异。最大绝对差 0.0625，最差行归一化平方误差 3.105×10⁻⁷，门限 10⁻⁵。误差定义为每行 `sum((y-ref)^2)/max(sum(y^2+ref^2),1e-30)`。未测试模型困惑度或业务准确率。EP8 只完成离线编译。

## 在输入量化前融合 Hadamard

H64 实验默认关闭。它测量第一层专家矩阵乘前的在线旋转成本，适用常规 H=5120、Top-8、已提供路由的 Decode。这里的 64 是变换的分块宽度，六路指后续 A8 的六个 FP4 分量，两者独立。

```text
BF16 [M, 5120] → 每行 80 个独立的 H64/8 → K32 动态量化 → 路由分发 → 专家计算
                                同一份 A8 和 scale ────────────→ 共享专家
Top-8 ID 与门控 → 原样复制，与上述输入处理并行
```

在 `_regular_prepare_into(..., hadamard64=True)` 中，AIV 每次装入 256 个 BF16，四个块并行做六级 FP32 加减，乘 1/8、舍入为 BF16，沿用原 MXFP8 量化。沿用 2048 元素分块和 1024 元素尾块。无额外算子启动或 GM 中间张量。每个 token 增加 30,720 次标量等效加减、5,120 次缩放，以及重排与转换。输入准备位于主算子之前，整层新增时间需测量。

真实模型用归一化块对角矩阵 Q。在**量化前**按 K 维对所有路由专家和共享专家的第一层 gate、up 权重应用 `W' = W Q`，再分别量化打包。因为 `Q Qᵀ = I`，未舍入时 `(X Q)(W Q)ᵀ = X Wᵀ`。路由器仍看原输入，SwiGLU 和第二层不变。不能直接复用原量化权重来验证模型等价性。BF16 极值可能使 FP32 蝶形溢出，应单独检查真实激活的有限性与量化损失。

在已分配且空闲的设备执行。EP8 的宿主机先通过 `tests/with_idle_ep8.sh` 取得同机共享锁，容器内执行时由宿主机包裹前台容器命令。

```bash
# 单卡输入准备，观察短算子连续运行的成本，含奇数行尾块
bash run.sh regularprep --hadamard --sizes 1 2 4 8 --samples 48 --repeats 5 --inner 32
# 单卡整层（可选）
bash run.sh hadlocal --sizes 2 4 8 --patterns uniform
# 八卡整层，每个场景同轮交错测四条图
bash run.sh hadep8 --sizes 2 4 8 --patterns uniform --seeds 9013 1423 \
    --samples 24 --repeats 5 --output results/d8had.json
```

整层测试将同一份合成权重视为各自输入坐标系内已打包的权重，固定输入、路由和内存布局，隔离在线开销。开启旋转时，用 CPU 旋转再单独量化作参照，逐字节检查 A8、scale、路由和门控。两种输入各有等值 W8 输出参考，要求计数和回放一致，最差行归一化平方误差不超过 1e-5。两组输出之间不做等值断言，不能据此评价模型精度。

| 要回答的问题 | 基线 | 候选 |
|---|---|---|
| 六路 W2 的 H64 开销 | `zipahead` | `zipahead_h64` |
| 六路 W4 的 H64 开销 | `six` | `six_h64` |
| 两边都旋转时 W2 的收益 | `six_h64` | `zipahead_h64` |
| 仅 W2 旋转后还有多少优势 | `six` | `zipahead_h64` |

保留原始 JSON。每个回放样本先取跨 rank 最大耗时，再取分位数。每个场景的 `h64_overhead` 记录开启减关闭的 P50、P95 差值，正值代表变慢。不同 M、种子和路由先配对，再按分布分别汇总。输入准备探针与整层回放的计时边界不同，不能直接相加。

## 工作如何重叠

```mermaid
flowchart LR
  counts["每个专家实际收行数"] --> choose{"1 到 8 行？"}
  choose -- 是 --> cold["AIV1 拆成六行 FP4"]
  choose -- 是 --> b4["AIV0 位运算解包到 FP4"]
  choose -- 超过 8 --> hot["AIV1 保持一行 FP8"]
  choose -- 超过 8 --> b8["AIV0 解包到 FP8"]
  b4 --> four["UB 四个 32 KiB 槽"]
  b8 --> two["同一 UB 两个 64 KiB 槽"]
  four --> l1["L1B 三个槽"]
  two --> l1
  cold --> cube["Cube 先搬 A 和 scale，再等 B"]
  hot --> cube
  l1 --> cube
  cube --> fix["FIX 返回结果"]
  fix --> fold["AIV1 按路径合并分量"]
  fold --> out["FC1 后做 SwiGLU 与量化，FC2 后 Combine"]
```

零行专家跳过。按专家有效行数决策，单次层调用可同时运行两条路径。分发、权重生产、Cube 和后处理共用同一判定。Top-8、专家位置和 Combine 顺序不变。激活在收到后才拆分，因此跨卡仍搬一份 A8。六路的数学分解见 [W4A8 六路设计](W4A8_SIX.md)。

一块 256×256 权重从 HBM 读 16 KiB。下面描述稳态下哪些工作可以并行，实际间隔需要靠打点测量。

```text
MTE2   预取压缩 B[i+2]     ── 下一组的头三块可提前进来
V      解包 B[i+1]         ── 解包结束立即释放压缩槽
MTE3   写 B[i] 到 L1B      ── 只等自己的解包完成和对应 L1B 空槽
Cube   计算 B[i−1]         ── 最后一次搬到 L0B 即可归还 L1B
AIV1   分发 / 激活拆分 / 上一组结果合并
```

`zipahead` 保持三个压缩槽。K5120 和 K1536 分别有 20 和 6 块。在一组的末三块，逐块复用 V 已释放的槽来预取下一组。先保存当前长度和计算格式，避免跨 FC1、FC2 或专家时误用下一组模式。FP4 用独立的四个半槽，FP8 必须同时拿到两半才能写，最后全部回收后再执行 Combine。L1B 三槽和 Cube 事件编号保持原状。

## INT2 与 MXFP2

| 二位码 | 00 | 01 | 10 | 11 |
|---|---:|---:|---:|---:|
| 自定义 MXFP2 | +0.5 | +2 | −0.5 | −2 |
| 补码 INT2 | 0 | +1 | −2 | −1 |

两者每字节装四个码，另有每 32 个权重一字节的 UE8M0，平均 2.25 bit/权重。两种码本共用同一批码、缩放、输入、路由和共享专家，各自生成等值 W8。相同的码对应不同的数值，不能用这组数据比较量化损失。

- 在[共用查表实现](../evidence/w2-six/codes1.json)的 30 组实测中，INT2 比 MXFP2 的 P50 降低 0.194%（单路）和 0.187%（六路）。[提前重排版](../evidence/w2-six/codes2.json)的 INT2 六路比 MXFP2 六路增加 0.086%。这几个差异都很小。每轮覆盖 M=1、2、4、8、16，均匀、热点和混合路由及两颗种子。
- 新位运算版利用 MXFP2 的特殊取值。先生成两倍权重 ±1、±4，对应 FP4 E2M1 码 2、6、A、E，直接通过移位、掩码和置位实现。在两层的 FP32 六路合并系数里各乘 0.5，还原原始结果。原始 K32 scale 不动。INT2 的 FP4 编码为 0、2、C、A，需要额外的位运算，合并系数不变。两种码本的大行数路径均直接展开原值到 E4M3。
- 六路改变累加次序。极端 scale 下需额外检查 FP32 中间值溢出与下溢。设备上独立验证了权重展开的字节，仍需对实际模型做端到端校验。

| AIV0 探针，ns / 256×256 块 | 解包 | 解包和写 L1 | 含读取和握手 |
|---|---:|---:|---:|
| MXFP2 单路 zipi | 252.89 | 327.71 | 335.14 |
| MXFP2 六路在线重排 | 471.27 | 497.67 | 498.67 |
| MXFP2 六路提前重排 | 329.95 | 337.04 | 336.82 |
| MXFP2 六路位运算 | 112.60 | 174.50 | 220.12 |
| INT2 六路位运算 | 269.07 | 275.71 | 285.17 |

[查表轮](../evidence/w2-six/aiv2.json) 36 个样本，[位运算轮](../evidence/w2-six/bitsfix.json) 16 个样本，短长循环 72/180，4 个数据区，5 次回放。结果采用长短循环差分，不能相加，也不包含真实专家计算。早期位运算版出现第二个向量重复第一组的问题。改为独立寄存器后，两种码本在这三项探针的 eager 和回放中均通过 UB 字节校验。

## 接入与复测

适用 EP1 每卡 M≤64 或 EP8 每卡 M≤8，各 rank 使用相同变体。每个 token 有效 Top-8 ID 必须互异，确保单专家不超过 64 行。先预打包原始权重。一次推理只需保留一种布局。复测脚本为对照同时构造多种布局。

```python
import deep_gemm as dg

# 每层 raw 是 (uint8[E,N,K/4], int16[E,N,K/64])，每个 int16 装两个 K32 scale。
l1, l2 = dg.transform_w2a8_weights(raw1, raw2, weight_format="mxfp2", layout="zip_bits")
# buf 使用 fp8xmxfp2+fp8xmxfp2。INT2 同时改为 weight_format="int2" 和 fp8xint2+fp8xint2。
# 先将激活、scale、专家 ID 和路由权重写入 buf。shared1/2 按既有共享专家接口打包。
dg.fp8_fp4_mega_moe(y, l1, l2, buf, shared1, shared2, activation="swiglu",
                    low_latency=True, w2_variant="zipahead")
```

| 变体 | 加载布局 | 用途 |
|---|---|---|
| zipflow / zipd | zip4 | 原单路 / 调整调度的单路，MXFP2 |
| zipauto / zipwide / zip6 | zip4 | MXFP2 按专家行数 ≤2 / ≤4 / ≤8 走六路 |
| ziplut / ziplut6 | zip_lut | 共用查表单路 / ≤8 行六路 |
| zipnative | zip_native | 加载时提前重排，≤8 行走六路 |
| zipbits / zipahead / zipa8 | zip_bits | 位运算 / 增加权重预取及四槽 / 再增加激活配对查表 |

Prefill 可用 `dg.transform_mxfp2_for_prefill(raw1, raw2)` 在加载时直接生成 W8A8 NZ 权重，按既有 W8A8 接口执行。权重主体是压缩版的四倍，scale 大小不变。只验证了 CPU 布局和数值一致性，未计入上述收益。

在已分配的空闲设备上进入本目录执行。复现主表用第一条，完整对照可用第二条。EP8 在宿主机取得独占资源后执行第三条。

```bash
bash run.sh ziplocal --sizes 2 4 8 --patterns uniform --variants zipbits zipahead zipa8 --compare-six --seeds 9013 1423 --samples 24 --repeats 5 --output results/ovD.json
bash tests/zip_recheck.sh ep1
NPU_EP8_LOCK=/tmp/npu121.lock bash tests/with_idle_ep8.sh bash tests/zip_recheck.sh ep8
python3 tests/zip_report.py ../evidence/w2-six/ovD.json --base six
```

打点必须单独建目录，避免污染常规图计时。下例在本机单卡测同一握手的两侧。偶数核记录 Cube 等 B，奇数核记录 AIV0 等 L1B 空槽。每个核抽一个块，用同管道空栅栏作对照。记录的是抽样 cycle，不能累加成整层等待。新脚本同时插桩了先等 B 和先搬 A 两种控制流。

```bash
trace_dir=$(mktemp -d)
python3 tests/regular_trace_build.py "$trace_dir/edges" --mode edges
(cd "$trace_dir/edges" && bash tests/zip_recheck.sh trace)
```
