# M2 MegaMoE W2A8 Decode · Ascend 950DT EP8

## 常规 W2A8 Decode 六路版

[六路 W2 设计、接入和复测](W2A8_SIX.md) 提供 MXFP2 和 INT2 的设备侧解包与按专家行数切换。常规 H=5120 单卡均匀路由 M=2、4、8 共 6 组，MXFP2 `zipahead` 的整层 P50 相对单路 `zipflow`、原版 W4A8、六路 W4A8 的配对耗时降幅中位数分别为 21.05%、29.82%、14.20%。保留原有默认策略，EP8 待测。

## 常规 W4A8 Decode 六路版

[六路设计、接入代码与单卡数据](W4A8_SIX.md) 适用于 H=5120、I=1536、Top-8 和每卡 M≤8。使用原始 E2M1 权重重新打包，并在打包和调用时都传 `w2_variant="six"`。默认路径保持不变。单卡均匀路由 M=2～8 的 21 组中，整层 P50 相对原 W4A8 的配对降幅中位数为 18.98%。六路归约存在 BF16 舍入差异，EP8 只完成离线编译。

## 常规 MoE 对照实验

### EP8 整层验收

先验收常规 Prefill，再单独看 Decode 和可选的 H64。三组使用同一专家形状。先确认单机八卡健康且空闲，在宿主机通过 `tests/with_idle_ep8.sh` 和同机约定的 `NPU_EP8_LOCK` 持锁。若通过容器运行，由宿主机包裹前台容器命令。下列命令在已配置 CANN 的独立工作目录中执行，每轮使用新结果路径。

```bash
# P 先做精度检查，覆盖偏斜和环形缓冲复用
bash run.sh prefill8 --eager-only --sizes 128 512 4096 --seeds 3053 \
    --patterns uniform skew --output results/p-check.json
# 正式对照使用相同输入和外部路由。默认 24 个样本，每个样本回放 4 次
bash run.sh prefill8 --variants w4 zipflow zipi zip4 --sizes 128 256 512 1024 2048 4096 \
    --patterns uniform skew --seeds 3053 7879 --output results/p-layer.json
python3 tests/zip_report.py results/p-layer.json --base w4 --max-m 4096 --pattern uniform
python3 tests/zip_report.py results/p-layer.json --base w4 --max-m 4096 --pattern skew
# D 单独对照六路，H64 的四组图见 W2A8_SIX.md
bash run.sh zipep8 --compare-six --variants zipahead --sizes 2 4 8 --patterns uniform mixed hot \
    --seeds 9013 1423 --samples 24 --repeats 5 --output results/d-layer.json
python3 tests/zip_report.py results/d-layer.json --base six --pattern uniform
```

- P 主对照为 `zipflow` 和常规 `w4`，额外两种 W2 调度使用相同的打包权重。两侧都用相同的独立输入量化和路由复制。偏斜路由提高每卡两个专家及前两个目的 rank 的采样权重，每个 token 不放回选 8 个专家。原始记录保留逐卡收行数与最重卡相对平均值，按分布和 M 分开解读。
- P 要求与等值 W8 输出逐元素一致。D 六路允许合并顺序造成的 BF16 舍入，按[六路说明](W2A8_SIX.md)检查最差行误差。每组要求路由计数正确、换输入回放和恢复后回放都与各自的 eager 结果逐元素一致。W8 来自同一份合成 MXFP2 权重，仅作实现正确性参考。
- 计时从 BF16 输入准备到共享专家与路由专家合并，含跨卡分发、两段 GEMM、SwiGLU 和回传。路由器打分、Top-K 选择和权重离线打包在范围外。每个样本先取各 rank 的连续回放平均耗时，再取八卡最大值，最后计算 P50 和 P95。保留原始样本，逐个种子配对计算耗时降幅。整层数据不能推定整模型速度或量化精度。

### 布局与基础复测

`regular` 采用 GLM-4.5 的专家形状。H=5120，专家中间宽度 1536，160 个路由专家，Top-8，1 个 W8A8 共享专家。各卡输入只量化一次，专家外没有降维和升维。SwiGLU 后做第二次矩阵乘，核内合并 8 路路由结果和共享输出。M2 的自动策略保持原样。

已有的 `striped` 权重默认走 `paired`。常规小批量解码的 EP8 旧基线为 `--w2-variant twice4`。它与 `mul4` 共用 `layout='mul'`，两个路由层都要重新打包。详见[常规 D 的设备打点和整层对照](REGULAR_AIV0.md)。

[单卡瓶颈定位与 EP8 复测](REGULAR_BOUND.md) 包含单卡本地整层回放、AIV0 与 Cube 握手打点和 EP8 复测脚本。可选的 `zipi` 和 `zipflow` 都使用 `layout="zip4"`。已有 `zip4` 权重可直接切换，两者都未切为默认。单卡 H=5120，M=2～8，21 组均匀路由中，`zipflow` 相对同轮 W4A8 的 P50 耗时降幅中位数为 11.83%。优先复测 `zipflow` 和仅调整 UB 排布的 `zipi`。本轮尚未运行 EP8。

W4 和 W8 使用 `base`。三者使用相同的合成权重值、K32 比例和外部路由。精度检查覆盖等值 W8 输出和路由计数。性能测量包含 BF16 输入量化、路由复制、通信、专家计算和合并，排除路由器打分和 Top-K 选择。每个输入轮换 6 种捕图顺序，在计时外换输入并校验回放结果。每个样本取各卡连续回放的单次平均时间，再取 EP8 最大值。

在已加载 CANN 的环境中运行离线检查。运行各组设备测试前先确认 EP8 空闲，可从宿主机使用 `tests/with_idle_ep8.sh` 持锁。

```bash
bash run.sh cpu
W2_PROBE_REGULAR=1 W2_PROBE_VARIANTS=paired,mul4,twice4,w4,w8 bash run.sh compile
bash run.sh regular --task precision --sizes 2 8 512 2048 4096 --seeds 127 --share --output results/reg-check.json
bash run.sh regular --task perf --sizes 2 4 8 1 3 5 6 7 --seeds 1423 2371 6301 7771 9613 --samples 36 --repeats 7 --share --output results/reg-d.json
bash run.sh regular --w2-variant twice4 --task perf --sizes 2 4 8 1 3 5 6 7 --seeds 1423 2371 6301 7771 9613 --samples 36 --repeats 7 --share --output results/reg-d-twice4.json
python3 tests/regular_report.py results/reg-d-twice4.share.json.gz --sizes 2 3 4 5 6 7 8
bash run.sh regular --task perf --sizes 512 1024 2048 4096 --seeds 3053 7879 --samples 24 --repeats 4 --share --output results/reg-p.json
```

该实验的入口和激活函数均与 M2 不同，需对照同轮的 W4A8。等值合成权重用于检查实现正确性，真实模型的量化精度需要另测。

[AIV0 单卡分段实测、msprof op 读表与 H=5120 小批量对照](AIV_PROFILING.md) 记录了 H=5120 的默认策略更新、独立解码和完整流水的差别。

## 内网复测任务 · INT2 与 MXFP2 · H=5120

在本分支的 `megamoe-w2a8` 目录下，使用同一台已分配且空闲的 8 卡 950DT。加载 CANN 和 torch_npu 环境，先用 `npu-smi info` 确认无其他用卡任务。运行以下一条命令即可串行完成六组测试。只查看命令清单时加 `--plan`。

```bash
bash run.sh int2_5120
```

**回传本轮生成的 `results/int2-5120-*/int2-5120.share.zip`。** 压缩包内含六份数值报告和一份汇总，保留格式、维度、版本、各专家计数、精度、逐轮耗时与分阶段数据。请原样回传，避免从控制台摘录。若中途失败，请回传已完成的 `*.share.json.gz` 和脱敏后的首个异常、rank、最近一条 `M2_EP8 eager`。原始 JSON 和机器日志留在内网。

| 项目 | 测试设置 |
| --- | --- |
| 固定参数 | EP8，Top-12，512 个路由专家，容量 4096，输入、输出、共享专家均为 5120，路由宽度 1536，K32 UE8M0 |
| INT2 | 补码值按 00 到 11 排列为 0、1、−2、−1。测试单表基线、四表 `lut`、`unroll2`、`unroll4` 和新位运算 `bits`。INT2 的 `auto` 与基线相同，只计一次 |
| 自定义 MXFP2 | 0.5、2、−0.5、−2。测试基线、`lut`、`bits` 和 `auto`，逐卡记录实际模板 |
| 精度 | M 为 1、64、65、129、512。覆盖均匀、热点、稀疏、空卡、空卡接收热点和各卡 M 不同，分别对照本组同值 W8 和 W4，要求输出逐元素一致 |
| 性能 | M 为 1、8、32、64、65、128、129、256、512。种子 127 和 542，正反交替测试，各轮取最慢卡 |
| 主核 | `phases.operator` 每组先准备输入，仅计 8 次连续 MegaMoE 主核回放的平均耗时，共 15 轮。包含路由和共享专家、Dispatch、Combine，不含输入准备和输出投影。回放后再做投影和精度检查 |
| 分段与整层 | `phases.timings` 保留三段诊断时间。正式整层看 `perf` 未拆图计时，融合和双流各 31 轮，每轮 8 次回放 |

先比较同一格式内各候选相对 `w2_fused` 和 `w4_fused` 的主核耗时，再看整层 P50、P95 和配对胜率。两组使用相同输入、路由和种子，各自的 W4、W8 表示本组 W2 的实际权重值。两种码本对应的数值不同，不能据此比较真实模型的量化损失。新 INT2 位运算仅在显式指定 `bits` 时启用，默认策略保留到上机验证后再评估。

## 实现与历史结果

本版优先使用项目自定义 MXFP2。两个路由专家矩阵在 HBM 保持 2 bit，AIV0 在片上直接展开为 E4M3，Cube 做 MXFP8 × MXFP8，AIV1 负责 Dispatch、激活量化和回传。共享专家用 W8A8，两个投影用 BF16。此目录是独立算子和测试工程，未修改仓库现有 K3 服务或 KV Cache 路径。

此前在 H=3072 的 950DT EP8 合成输入上，自动选择的 W2 与同值预展开 W8 的 BF16 输出逐元素相等。主机扩展已在 CANN 9.2.1 和 9.3 两套环境完成构建、动态加载与 Python 绑定检查。实际 checkpoint 的编码和 scale 仍需核对。

[H=3072 实测与复算](../evidence/megamoe_3832a1e_ep8/README.md) 包含 145 组严格精度回归、双流与融合入口的 P50/P95、分段和分项实验。对仓库原 W4，M=1024 融合入口从 912.50 µs 降至 596.33 µs。单独给 W4 相同的调度、查表和投影优化后，72 组 P50 比值中位数为 1.000×。这组历史数据未达到当时的 2× 整层目标。

[空卡回传专项验证](../evidence/megamoe_3832a1e_ep8/receive.md) 新增 52 组精度回归，包含第 0 卡本地输入为零、其余七卡路由全部集中到第 0 卡的情况。只有一张卡为空且其余各卡 M=1 时，双流比原自动策略多用 1.77 µs。已知此分布时可仅在空卡手动选 `mask`。

## H=5120 接入与测试

H=5120 已完成小批量融合入口对照，其他分布和完整多流精度仍需分别复测。上方 H=3072 的历史数据仅适用于原宽度。

当前测试以每卡 BF16 输入和输出 `[M,5120]` 为准。共享专家采用 W8A8，输入和中间宽度均为 5120。路由分支先降到 1536，经过 Top-12 专家和 Combine，再升到 5120。每个 rank 持有 512 个路由专家中的 64 个和一个共享专家。每卡容量 4096 时，对称缓冲区为 638 MiB。

```bash
bash run.sh cpu
bash run.sh smoke --hidden-size 5120 --compare-w4 --modes fused stream
bash run.sh check5120
bash run.sh decode5120
# 离线验证芯片代码编译与链接，不占用 NPU
W2_PROBE_MODEL_HIDDEN=5120 W2_PROBE_VARIANTS=mask,paired,balance,hybrid,hybrid8,mask3,table,wide,w4,w8 bash run.sh compile
```

`check5120` 对比同值 W8、W4、W2 和自动策略，检查均匀、热点、稀疏、空卡、空卡接收全部任务和各卡 M 不同的路由。均匀样本还独立对照框架 BF16 升维和 FP32 加权相加，分别覆盖 FP32 和 BF16 gate。此处比较同一组可表示权重的计算一致性，实际 checkpoint 的量化损失需要单独评估。

`decode5120` 对融合与双流入口各测 3 个种子、13 档 M，每组采 31 轮，每轮连续回放 8 次。报告保留每轮最慢卡用时。通用命令如 `speed` 可加 `--hidden-size 5120`。为兼容现有调用，未指定 `model_hidden` 的 SymmBuffer 和旧测试命令默认使用 3072。所有 rank 应配置相同宽度。变更宽度后重新创建缓冲区，并使用对应的共享权重与投影权重。

在空闲的单机 8 卡环境中先跑 smoke，确认通过后再依次运行两条 5120 命令。将 `results/check5120-*.share.json.gz` 和 `results/decode5120-*.share.json.gz` 返回即可。若出现超时，保留最后一条 `M2_EP8 eager`、首个异常与 rank 的脱敏摘要。

### 核对权重格式

W2 以 `uint8` 保存四个相邻的 2 位码。相同的字节可用两种规则解释。例如原始字节 `0xE4` 从低位到高位为 `00 01 10 11`，未乘 scale 时自定义 MXFP2 解作 `+0.5, +2, -0.5, -2`，补码 INT2 解作 `0, +1, -2, -1`。两条路径都在 AIV 上展开至 E4M3，再交给 Cube。需核对导出器的解码公式、位序和分组 scale，再选择对应的 `mma_type`。若使用普通浮点 scale 或额外零点，需另行适配，不能只改张量类型。

## 默认 MXFP2 解码路径

`m2_mega_moe(..., low_latency=True, w2_variant='auto')` 按本卡输入行数选择已编译的模板。每个 rank 使用同一个低延迟通信协议。空卡也必须调用。INT2、W4、W8、显式 Burst 和其他宽度的 M>1024 沿用原路径。需要回归时指定 `w2_variant='base'`。

| 本卡 M | 模板 | 主要变化 |
| --- | --- | --- |
| 0 | `wide` | 本卡无输入，仍计算其余卡分来的专家任务，使用按目的卡分组回传 |
| 2～8 且 H=5120 | `front2` | 采用 paired 解码。每域先让共享第一层负载较轻的 12 个核接前两轮路由任务，随后恢复 16 核。少于 4 个路由块时沿用原排程 |
| 1～64 的其余情况 | `mask` | AIV0 用位掩码和整数乘加直接生成 E4M3 字节，保留小批量行均衡 |
| 65～511 | `table` | 叠加稀疏拉取、FIX 槽轮换和按目的卡分组。利用连续来源索引，合读至多 4 行，按 Top-12 槽位逐行写回 |
| 512～1024 | `wide` | 同上，每次合读至多 8 行，尾部只搬有效行 |
| 1025～4096 且 H=5120 | `table` | 在常规回传路径启用 SiTUGLU 查表。跨卡协议不变 |

`table` 和 `wide` 在两个 beta 均为 10 时启用 SiTUGLU 激活查表，自定义 beta 仍直接计算。`flow` 便于单独测量关闭激活查表时的四行回传。所有默认路径都保留完整的跨卡完成握手。单独的 `early` 和 `comm` 实验才启用提前通知。

输入准备可选主辅双流或融合入口。后者在 1～1024 行且布局允许时将路由 ID 和门控复制并入降维，避免单独发射复制任务。M=1024 时延续 1023 行的降维分块，并将 BF16 升维与共享加权合并。前者在辅流完成共享输入量化和路由复制，主流负责降维与量化。

```bash
bash run.sh precision --compare-w4 --sizes 1 64 65 256 511 512 1024 1025 --patterns uniform hot sparse zero mixed
bash run.sh speed --seeds 127 542 983
```

`speed` 记录 W8、W4、原 W2 和自动选择的 W2，分别测试融合入口和双流。标签 `w2_auto_*` 表示优化版，`w2_*` 中没有候选名的为原版。每次 eager 和改输入后的首次图回放前清空目标路由，计时后再对照同模式的 W8。图回放校验结果记录在 `replay` 和 `timed`。`mixed` 仅用于精度，八卡各取 M 和 [0, 1, 64, 65, 128, 512, 1024, M] 对应值的较小者。

### H=5120 小批量复测

H=5120、EP8、每卡 M=1～8 时，若同一工作区上次调用的共享专家权重地址标记匹配，W2、W4 和 W8 对共享专家权重与 scale 使用相同的 L2 复用提示。每次仍从本次传入的权重指针加载。连续回放同一层更容易命中，多层轮换时需单独评估。M=0 不参与预测，其他形状保留 M=1 的旧策略。

M=2 时 BF16 升维每次取 K=256，先预取下一块再消费当前块。W2、W4 和 W8 共享相同的升维，结果仍先舍入到 BF16 再与共享专家加权求和。用 `paired` 对照 `auto` 可单独测前两轮分核的影响。显式 `front3` 测前三轮。在同一台机器上，单卡和八卡的性能任务都应从宿主机对同一文件执行 `flock`，锁覆盖空闲检查、编译后启动和整个计时过程。容器内私有的 /tmp 无法协调其他容器。

```bash
opts=(--hidden-size 5120 --sizes 2 --modes fused --weight-format mxfp2 --capacity 4096
      --transport hccl --share --compare-w4 --max-error 0 --samples 41 --repeats 10
      --seeds 1069 1801 3781 5827 9013 1321 2477 4019 6571 10061 11113 17011)
bash run.sh perf "${opts[@]}" --variants paired auto front3 --output results/m2-a.json
bash run.sh perf "${opts[@]}" --variants front3 auto paired --output results/m2-b.json
bash run.sh phases "${opts[@]}" --measure-core --measure-edges --variants paired auto --output results/m2-phases.json
bash run.sh perf "${opts[@]}" --patterns local24 spread24 ring24 local12 spread12 ring12 --variants paired auto --output results/peer.json
```

`--measure-edges` 分别回放输入准备和输出投影。独立回放会改变缓存和图间开销，不能将三段相加推算整层。整层结论以 `perf` 为准。路由对照中每卡固定 24 条路由，后缀为每卡活跃专家数。同后缀同种子的 512 个专家接收计数逐项相同。`local` 全本地，`spread` 每个目的卡分到 3 条，`ring` 全部发到下一张卡。三组均保留通信协议和完成握手。

### 单卡输入准备与 EP8 回放

`prepare` 只占用指定的单卡，默认对比串行、双流和融合输入准备。它会替换输入再回放，验证路由和共享量化结果、双流对串行的逐字节一致性，以及各入口相对各自 BF16 降维结果的量化精度。融合 GEMM 与框架 matmul 的舍入差异单独记录在 `fused_vs_serial` 中。单卡结果不含跨卡、专家和输出投影。

```bash
bash run.sh prepare --device 0 --sizes 2 4 8 --samples 40 --repeats 32 --output results/prepare.json
```

用同一张图内的各卡最大耗时比较整层。下列命令需要八张空闲卡。串行和双流同轮测量，融合另跑，避免把不同 GEMM 的输出当作同一个逐位金标。每个模式仍以同模式等值 W8 输出校验。原 M=3～4 默认是 `paired`，M=5～8 是 `balance`。P 的大 M 测试使用当前 W2 和 W4 共用的低延迟专家入口，4096 行使用 prefill 投影分块。没有测注意力或模型全链路。

```bash
common=(--hidden-size 5120 --weight-format mxfp2 --capacity 4096 --transport hccl
        --share --compare-w4 --max-error 0 --patterns uniform --seeds 1069 3781 9013)
bash run.sh perf "${common[@]}" --sizes 2 4 8 --modes serial stream --variants auto --output results/streams.json
bash run.sh perf "${common[@]}" --sizes 2 3 4 5 6 7 8 --modes fused --variants paired auto balance --output results/decode.json
bash run.sh perf "${common[@]}" --sizes 512 1024 1536 2048 4096 --modes fused --variants auto table wide --output results/large.json
```

`gap_10pct_us` 为 W2 的 P50 减去同模式 W4 的 P50 × 0.9，`gap_us` 继续用 0.8。小于等于零表示达到对应目标。汇总先按相同 M、路由和种子配对，再取中位数。两列中位数的比值可能不同。更多数据见[小批量和长输入实测](W2A8_EP8_RESULTS.md)。

### 可选的单 AIV 解码与小 M 升维

[整层复测及复现命令](W2A8_H5120_CONFIRM.md) 覆盖均匀路由、热点、稀疏路由和零行源。均匀路由 M=2～8，候选对同轮 W4A8 的 P50 降低 3.92%，对当前 auto 降低 1.00%。热点集中时 M=8 仍慢于 W4A8。

H=5120、MXFP2、EP8 下，可显式指定 `w2_variant="frontpipe256"`，沿用 `striped` 权重和原有通信协议，关闭 `w2_return_burst`。本地 M 允许 0～8，零行的卡仍须参与通信。性能对照优先看 M=2～8。`auto` 的选择保持原样。

`frontpipe256` 沿用 `front2` 的任务分配和单 AIV 权重生产。在路由专家上，Cube 先装入激活及 scale，再等对应的权重块。最后一份权重搬入 L0B 后即可归还 L1B 槽。M=3～8 的原生 BF16 升维复用 M=2 的小行数实现，行容量从 64 改成 16，K 分块从 512 改成 256，并预取下一块。W4、W8 和默认策略的升维保持原样。

以下命令需要八张空闲卡。加 `--rotate-captures` 后，W8 和基础 W2 固定在首尾，W4、auto 和一个显式候选轮流占中间三位。对每个输入穷举六种排列，按种子和 M 轮换起始排列。每组回放正反交替，`--samples` 是每个变体的样本总数，须为 12 的倍数。要求 `--compare-w4`、单独的 `fused` 模式、`--max-error 0`，并且不同时测试 burst。原始 `.share.json.gz` 保留逐个顺序的精度与计时，可用比较脚本离线复核。

```bash
bash run.sh perf --weight-format mxfp2 --hidden-size 5120 --transport hccl --capacity 4096 \
  --modes fused --patterns uniform --sizes 2 3 4 5 6 7 8 --seeds 22003 22064 \
  --compare-w4 --variants auto frontpipe256 --rotate-captures --max-error 0 \
  --samples 120 --repeats 7 --share --output results/rotated.json
python3 -I -S tests/compare_decode.py results/rotated.share.json.gz --output results/checked.json
```

### 可选双 AIV 解码

H=5120、MXFP2、每卡 M=2 可显式指定 `push8` 和 `direct8`，仍使用默认 `striped` 权重。两者沿用 `front2` 分核，允许本地 M=0 或 1 的卡参加混合路由。`push8` 仅将回传缓冲限制为 8 行。`direct8` 另外让两条 AIV 各展开 K=128，AIC 在读取完整 K=256 前等待两条独立的就绪事件。AIV1 用 3 个 8 KiB 压缩块和 2 个 32 KiB 展开块，占 88 KiB。两者均需显式选择，`auto` 仍沿用原策略。

```bash
bash run.sh perf "${opts[@]}" --variants front2 push8 direct8 --output results/m2-direct-a.json
bash run.sh perf "${opts[@]}" --variants direct8 push8 front2 --output results/m2-direct-b.json
```

### 可选 MXFP2 乘法解码

在加载时对两层路由权重调用 `dg.transform_w2a8_weights(l1, l2, weight_format="mxfp2", layout="mul")`，推理时显式选择 `w2_variant="mul4"` 或 `"twice4"`。两者分别在 UB 扫描一次和两次，仍只从全局内存读取一次。仅支持 H=5120、本卡 M=0～64。两者共用连续的五维权重 [E,N/256,K/256,64,256]，原始 checkpoint 与 K32 scale 不变。默认 `layout="striped"` 和 `auto` 继续使用四维权重。两种预排布字节数相同，不能通过 reshape 互换。

```bash
bash run.sh perf --hidden-size 5120 --weight-format mxfp2 --sizes 2 16 32 64 --variants auto mul4 twice4 --modes fused --compare-w4 --share
```

## W4A8 整层对照与通信实验

`--compare-w4` 增加投影版 W4A8。两层路由权重按 E2M1 每字节两个值打包，AIV0 在线展开，激活和共享专家保持 MXFP8。MXFP2 的四个值使用 E2M1 编码 1、4、9、12，复用同一组原始 K32 scale。在 W4 权重转换时补偿原有的 1/64 缩放。三个分支使用相同的 BF16 输入、投影、路由和数值等价的专家权重，依次使用同一个工作区。

```bash
bash run.sh comm
bash run.sh vector
bash run.sh precision --compare-w4 --variants bits comm
```

当前目标是整层 P50 耗时比同模式 W4A8 降低至少 20%，即 `P50(W2) <= 0.8 * P50(W4)`，对应 1.25×。每个 M、种子和路由分布单独判断。精确对照的 `perf --compare-w4` 会生成 `.summary.json`，`cases_p50_reduction_ge_20pct` 统计达标组数，`gap_us` 为正表示该组还需节省的微秒数。P50、P95 降幅均以正值表示耗时下降。旧的 2× 字段保留以便复算历史数据。这里验证了相同码本的实现等价性，真实权重从 BF16 量化到不同位宽后的模型质量需要独立评估。

| 候选 | 同场参考 | 观察点 |
| --- | --- | --- |
| `fix` | `combo` | Linear1 不超过 128 行时轮换 FIX 输出槽，逻辑行号不变 |
| `dispatch` | `combo` | 分散拉取任务，仅拥有有效行的核发布输入就绪计数 |
| `reduce` | `combo` | 每轮每个来源只读一次就绪进度，12 路同时就绪时用两次跨步搬运 |
| `send` | `peer` | 同一目的卡相邻两行合读，仍按路由槽分别写回 |
| `early` | `combo` | 尾批前允许对端预取完整专家的已回传行。仅在 32 个发送核全部确认写完后发布一次，跨块的热点专家等最后一块 |
| `comm` | `peer` | 同时启用上面五项。保留最终跨核同步、各卡最终完成标志及跨轮回收 |
| `bits` | `base` | 以整数运算将 MXFP2 或补码 INT2 直接展开成 E4M3 字节。保留各自码本和原有 K32 scale |
| `unroll2`、`unroll4` | `lut` | 对比每次同时处理 2 或 4 个压缩向量 |
| `fifo`、`pipe`、`arith` | `base`、`unroll4`、`bits` | 将预取改为四槽流水，每次加载一块 |

## 其他 W2 提速实验

在内网已分配的空闲 8 卡 950DT 上加载 CANN 后执行。若时间有限，先跑第一条。脚本自动构建并在同一进程对照 W8、原 W2 和候选，原路径在数据中仍作为独立基线。

```bash
bash run.sh tune
bash run.sh cube
bash run.sh phases
```

回传本轮生成的 `results/*.share.json.gz` 即可。保留专家计数、精度和逐轮计时，省去机器信息和本地路径。用 `python3 tests/compare_decode.py results/tune-<批次>.share.json.gz` 在 CPU 上复算。原始 JSON 只留在内网。

- `tune` 交替正反序回放完整图，统计同一组输入、相同模式下的八卡最大耗时，计算每轮 W8/W2 与原 W2/候选的比值。大于 1 表示候选快。先筛选，再用 `bash run.sh perf --variants ahead stripe --share` 等命令做 31 轮复测。1.2～1.5 倍是相对同模式 W8 的目标。
- `cube` 沿用 `ahead` 的 AIV0 预取并比较下表的优化。已跑过 `tune` 时可只执行 `cube`。快速筛选用 `bash run.sh cube --sizes 8 32 256 --seeds 127 --samples 9 --modes fused`，只看候选趋势。选好后要在两颗种子及常用输入上复测。
- `phases` 用三个独立的图记录输入准备、专家主核含通信、输出投影与加权。每轮保留总耗时最慢卡的三段时间。分图有额外开销，不能相加各阶段最大值，也不用于正式提速结论。
- `--variants lut pair ahead stripe` 分别对照四张寄存器表、每次搬两块、跨任务提前读取、首块优先读取。每个候选都用同一份打包权重，复用 W8 的通信工作区。单独验证可执行 `bash run.sh smoke --variants lut pair ahead stripe`，或在 Python 的 `m2_mega_moe` 传入 `w2_variant='ahead'`。原实现为 `base`，Burst 作为独立对照。
- `W2_PROBE_VARIANTS=lut,pair,ahead,stripe bash run.sh compile` 只离线编译选中版本。CPU 模拟检查压缩块、展开字节、跨任务调度和事件归还，无法验证真实异步并发。

### Cube 与回传对照

| 候选 | 同场参考 | 改动 |
| --- | --- | --- |
| `overlap` | `ahead` | 先把激活及其 scale 搬到 L0A，再等 AIV0 提交权重。B 读完立刻归还 L1B。单 B 槽下把等待推迟到实际写 B 前 |
| `double` | `overlap` | B 分成两个 32 KiB 槽，路由有效行数至多 128 时尝试 N256 × K128，保留双槽的 A 复用保护 |
| `compact` | `overlap` | 每个专家块有效行数至多 32 时把 K1536 激活一次搬入 64 KiB 的 A 槽，6 次权重读取共享此槽 |
| `scales` | `overlap` | 使用两个各 64 对 scale 的槽，将共享专家 K3072 的两次 scale 搬运合并 |
| `combo` | `overlap` | 同时启用双 B 槽、小块激活合并和双 scale 槽 |
| `peer` | `combo` | 将按目的卡连续回传的范围从 65～128 扩展至 65～256，仅看 129～256 的差异 |

每个候选在 JIT 编译时固定，运行期间不做自动切换。全量精度回归可用 `bash run.sh precision --variants combo peer`，按初筛结果替换候选。更改 K 分块的候选仍按逐元素完全一致验收。对比工具只在同一次运行有对应参考时输出逐步加速比。

## 离线验证和构建

将整个 `megamoe-w2a8` 目录带入内网即可。构建所需的 DeepGEMM、DeepJIT 和 magic_enum 源码已固定在 [deepgemm](deepgemm/UPSTREAM.md)。运行器不访问网络，不安装或替换环境中的 deep_gemm。

构建主机扩展需要 Linux aarch64、CANN 工具链及配套 HCCL、Python 3.10+、torch、torch_npu、setuptools 和支持 C++20 `<format>` 的宿主编译器。先加载机器上的 CANN 环境。未设置 `CC` 和 `CXX` 且系统编译器缺少 `<format>` 时，脚本会在 aarch64 上优先选用 CANN 自带的 HCC 编译主机扩展。脚本保留当前环境的 libstdc++ 搜索顺序。为便于上游 JIT 调用编译器，解压目录避免空格。

```bash
cd megamoe-w2a8
bash run.sh cpu
bash run.sh compile
bash run.sh build
```

- `cpu` 只需 CPU PyTorch 和 C++20。测试实际 SIMD 解包和 AIV0 代码，用同步内存操作模拟搬运和事件，比较 32 个核的供数与计算顺序。该测试无法验证片上并发、设备编译或跨卡可见性。
- `compile` 仅需 Python 标准库和 CANN 工具链。提取主机 JIT 的源码模板，按 M=64、65、129，MXFP2、INT2 和两种回传策略离线生成各候选的特化。检查 Bisheng 编译、链接及混合核元数据，详情见 `.run/offline/*/summary.json`。不加载内核，不初始化设备。
- `build` 构建本目录的 Python 主机扩展。结果位于 `deepgemm/build`、`deepgemm/deep_gemm/_C*.so` 和 `.run/`。运行时仍会在首次调用时 JIT。

### CANN 9.2.1 主机扩展兼容

如果之前构建时找不到 `aclnnop/aclnn_gemm_syrk.h`，更新代码后在 `megamoe-w2a8` 目录执行 `bash run.sh build` 即可单独复查主机扩展。该步骤不启动服务或 EP8 任务。成功时最后一行以 `Host extension built.` 开头。

构建使用当前 `ASCEND_HOME_PATH` 指向的工具包检测头文件，日志会显示所选路径。

| 构建日志 | `batched_syrk` 的实现 |
| --- | --- |
| `batched_syrk backend: ATen bmm` | 缺少 SYRK 头文件时采用批量矩阵乘法计算完整的 A × Aᵀ，保留 Python 入口 |
| `batched_syrk backend: aclnnGemmSyrk` | 使用工具包提供的原生 SYRK，按声明选择参数 |

两种构建都使用同一套 MXFP2 Decode 内核。MegaMoE 不调用 `batched_syrk`。

## EP8 建链复查

旧版在首次 `HcclChannelAcquire` 返回错误 4。底层记录为 `DEV_NET` 监听 16666 失败，随后 `BatchCreateSockets` 和 `CreateChannels` 失败。另有 GE 加载 `custom_cot` 缺少 C++ 符号的日志。两者是否相关仍需分别复查。当前版本可继续用 CANN 9.2.1。

在内网单机已分配的 8 张空闲 950DT 上，加载原 CANN 环境后执行以下命令。先确认 `npu-smi info` 中的卡和进程。脚本会自动重建过期的主机扩展。

```bash
cd megamoe-w2a8
npu-smi info
bash run.sh hccl
```

`hccl` 只做一次普通 all-reduce、创建工作区、核对 7 个 peer 的映射，再释放视图并销毁进程组。它不加载模型权重或启动 MegaMoE 内核。一次任务默认限时 180 秒，可用 `DG_HCCL_TIMEOUT` 调整。只有启动器正常退出、8 个 rank 全部完成才返回成功。初始化通过后仍要另行验证实际跨卡读写、精度与性能。

- 只回传检查过的 `results/hccl-*/summary.json` 和提交号。原始 `console.log`、plog、进程信息和地址留在内网。摘要只提取已知字段。没有匹配项时仍可在内网查看原始日志。
- `findings.listen_failed` 表示设备端口监听失败。`npu_ports` 是启动配置，`listen_observed` 记录日志中看到的设备端口类别。未指定时，脚本给全部 rank 设置 [HCCL_NPU_SOCKET_PORT_RANGE=auto](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/commlib/hcclug/docs/en/user_guide/hccl_env/HCCL_NPU_SOCKET_PORT_RANGE.md)。已有非空配置优先。如果仍然失败，核对当前设备是否已有其他任务及 [ServerInitAll 的实际端口](https://github.com/hicann/hcomm/blob/9.2.0/src/legacy/ascend950/framework/resource_manager/socket/socket_manager.cc#L251-L276)，可用内网分配的空闲 NPU 端口段再启一轮。torchrun 的 MASTER_PORT 管理主机 rendezvous，无法解决设备端监听失败。
- `findings.ge_wait_symbol_error` 表示 GE 日志仍出现相应错误。`has_wait_3_4_30` 检查各进程已加载的 libstdc++ 能否解析 `std::condition_variable::wait@GLIBCXX_3.4.30`。若值为 false，在内网用 `readelf -Ws --wide /path/to/libcust_opmaster_rt2.0.so | grep condition_variable4wait` 核对插件实际要求，再检查是否有外层脚本给 LD_LIBRARY_PATH 前置了 HCC 的 lib64。无需修改系统库。
- 若普通 all-reduce 已通过，错误仍限定在 HCCL 的 AIV 建链，另起进程执行 `bash run.sh hccl --transport ipc`。仅当这条路径 8/8 通过时才考虑在后续 smoke 中加同一参数。

### 两条工作区映射路径

默认 HCCL 路径按 peer 寻找由近到远可用的 UB_MEM 链路，复制完整端点并保留 SDK 的默认通知数量。W8 和 W2 依次使用同一份工作区。容量 4096 时每卡注册 606 MiB，省下第二份 606 MiB。两次计算各自填充输入并返回独立的 BF16 结果。两个视图不能并发运行。

可选的 `--transport ipc` 仅适用于单机 torchrun EP8。在普通 HCCL 集合通信中交换进程号和 [ACL IPC](https://github.com/hicann/runtime/blob/9.2.0/docs/zh/api_ref/11-07_IPC_memory_sharing.md#L49-L99) 元数据，每卡只授权其他 7 个进程，绕开工作区的 HcclChannelAcquire。设备侧继续使用原 AIV 地址偏移表。销毁时先释放所有借用视图，再由所有 rank 同步关闭远端映射，最后释放本地内存。失败后结束该组进程，不在原通信域重试。该路径尚未经真机验证。

需要进一步分离原因时，以下命令各自启动全新的进程组，按需选择。

| 命令 | 目的 |
| --- | --- |
| `bash run.sh hccl --buffers bare` | 不注册自定义内存，仅申请 AIV 通道 |
| `bash run.sh hccl --buffers tiny` | 注册 2 MiB 并校验所有 peer 的标签、大小和地址 |
| `bash run.sh hccl --capacity 256` | 用小容量的实际工作区验证复用 |
| `DG_HCCL_DESC=minimal bash run.sh hccl` | 由 HCCL 按协议和 rank 选择端点 |
| `DG_HCCL_DESC=legacy bash run.sh hccl --buffers both --no-warmup` | 对照原先的第二层链路、3 个通知和两次独立注册 |

## 可选 EP8 验证

以下命令需要单机 8 张已分配的 950DT（每卡 32 AIC）。先核对可见卡和进程占用。默认用自定义 MXFP2，旧版二补码可用 `--weight-format int2` 单独选择。

```bash
npu-smi info
bash run.sh smoke
```

- `smoke` 自动构建本目录扩展，启动 8 个进程，按 M=1、64、65、129 触发三种低延迟派发配置。每个输入先跑预展开 W8 对照，再跑 W2。第一次有 JIT 耗时。
- 只定位一条路径时执行 `DG_JIT_PRINT_COMPILER_COMMAND=1 bash run.sh smoke --sizes 1 --modes serial`，确认后再加入 `stream` 和 `fused`。发生挂起时保留首个错误、各 rank 日志、设备型号和触发的 M。

## 精度和性能

```bash
bash run.sh precision --compare-burst
bash run.sh perf --compare-burst
# 尾部、热点、空 rank 分开跑
bash run.sh precision --sizes 255 256 257 4095 4096 --patterns uniform hot zero --seeds 127
bash run.sh perf --sizes 8 64 128 --patterns hot sparse --compare-burst --samples 31 --repeats 8
```

结果默认写到 `results/*.json`，可指定 `--output`。固定注册容量默认 4096，`--sizes` 按每卡输入 M 指定。均匀路由时每个本地专家期望收到 M × 12 / 64 行。每组保存 512 个专家的全组计数、最大行数和空专家数，并用设备接收计数核对。热点用同一组 12 个不同专家，稀疏用 -1 屏蔽部分或全部路线，空 rank 用第 0 卡 M=0，其余卡正常输入。

| 比较项 | 保持不变的条件 | 检验目标 |
| --- | --- | --- |
| `w2_stream` 和 `w8_stream` | 同一组解码值、scale、输入和路由，均用辅流 | 在线解包、核间分工和权重流量的综合影响 |
| `w2_stream` 和 `w2_serial` | 同一个 W2 专家主核 | 输入准备的双流收益 |
| `w2_fused` 和 `w2_serial` | 同一个 W2 专家主核 | 原生融合入口收益 |
| `w2_burst_stream` 和 `w2_stream` | W2 布局与输入流一致 | 拉取完成后的第二次回传尝试 |

这里的 serial 只指入口串行。所有模式均保留核内通信重叠。默认要求整层 BF16 逐元素相等和所有专家计数正确，并拒绝非有限值。可显式指定 `--max-error` 进行定位，指标为各行 `sum((a-b)^2) / max(sum(a^2+b^2),1e-30)` 的全组最大值。放宽阈值必须记录。合成 W8 对照可分离实现误差，实际模型量化损失需另用真实权重及业务样本验证。

性能模式先验证 eager，再更改输入、专家顺序和共享门控，核对图重放。计时排除 JIT、构图、接收计数和主机检查。各卡计时区间为多次整层 graph replay，每次采样取各卡平均耗时的最大值，交替正反顺序测各版本。JSON 包含原始微秒样本、P50、P95、配对胜出数和速度比中位数（基线耗时除以候选耗时），另记源码摘要、扩展哈希与 JIT 路径。先看常用 M 下最慢卡的结果，再查热点和边界是否回退。整层时延差不能直接解释为被掩盖的通信时间。

## 权重和模型调用

两种格式共用 `uint8` 存储和 K32 共享指数。自定义 MXFP2 仅表示本项目的 1∶4 对称码本。加载时应按 checkpoint 元数据选择模式，并在变换和 SymmBuffer 中使用同一 `mma_type`。已打包的字节本身无法区分两种编码。

| 模式 | 00 | 01 | 10 | 11 | E4M3 查表常量（小端） |
| --- | ---: | ---: | ---: | ---: | --- |
| `fp8xmxfp2+fp8xmxfp2` | +0.5 | +2 | −0.5 | −2 | `0xc0b04030` |
| `fp8xint2+fp8xint2` | 0 | +1 | −2 | −1 | `0xb8c03800` |

- `dg.quantize_mxfp2(weight)` 离线处理 CPU 浮点权重，返回行优先的 packed 和 scale。沿 K 每 32 个元素共享一个 UE8M0，重建值为码值乘以 `2**(scale_byte-127)`。相邻的两个指数按小端合为 int16，255 为保留值。算子直接使用原始指数，无额外偏移。合计每个权重 2.25 bit，未计对齐。
- 每组从 `floor(log2(amax/2))` 附近的 −3 到 +4 搜索整数指数，并以重建平方误差最小为准。给定尺度 s，幅值大于 1.25s 时取 2s，否则取 0.5s。码本没有零，原始零的符号由位置散列决定，全零组用最小指数 −127。需要精确保零的稀疏模型应单独评估。
- 有现成码时，用 `dg.pack_mxfp2(codes)` 打包值域 0～3 的 uint8 索引，每字节第一个码放在低两位。`dg.unpack_mxfp2(packed)` 返回未乘 scale 的码值，`dg.dequantize_mxfp2(packed, sf)` 恢复 FP32 权重。转换已有 MXFP4 包时须先还原原值并重新选指数和码。
- 老接口 `dg.transform_w2a8_weights` 省略 `weight_format` 时仍按 INT2 接收 int8 或已打包 uint8。自定义格式可显式传 `weight_format="mxfp2"`，或如下面的示例统一使用 `mma_type`。
- 每个 rank 按全局 ID 顺序持有连续的 64 个专家。Linear1 的 N 前半为 gate，后半为 up。下表使用未压缩的逻辑 shape，行优先 packed W2 输入将权重最后一维除以 4。推荐先在 CPU 完成一次转换，再将结果拷到目标 NPU。

| 张量 | 逻辑权重 | scale (int16) |
| --- | --- | --- |
| 路由 Linear1 | [64,3072,1536] | [64,3072,24] |
| 路由 Linear2 | [64,1536,1536] | [64,1536,24] |
| 共享 Linear1，H=5120 | [10240,5120] E4M3 | [10240,80] |
| 共享 Linear2，H=5120 | [5120,5120] E4M3 | [5120,80] |
| 共享 Linear1，H=3072 | [6144,3072] E4M3 | [6144,48] |
| 共享 Linear2，H=3072 | [3072,3072] E4M3 | [3072,48] |

```python
# 在初始化 HCCL EP8 和本进程的 NPU 后，加载权重时执行一次。
import torch
import torch_npu
import deep_gemm as dg

# 原始 CPU 浮点权重按 rank 分片。若已有同格式的 packed 和 sf，直接使用。
w2 = dg.MXFP2_W2A8
q1, sf1 = dg.quantize_mxfp2(gate_up_weight)
q2, sf2 = dg.quantize_mxfp2(down_weight)
buf = dg.SymmBuffer(ep_group, 512, 4096, 12, 1536, 1536, num_shared_experts=1,
                    mma_type=w2, activation='situglu', m2_projected=True, model_hidden=5120)
routed = dg.transform_weights_for_mega_moe((q1, sf1), (q2, sf2),
                                          mma_type=w2, activation='situglu')
routed = tuple(tuple(t.npu() for t in pair) for pair in routed)
shared = dg.transform_weights_for_mega_moe((sw1, ss1), (sw2, ss2),
                                          mma_type='fp8xfp8+fp8xfp8', activation='situglu')
shared = tuple(tuple(t.npu() for t in pair) for pair in shared)
side = torch.npu.Stream()  # 在图捕获前创建并保留

# 每次前向。x 为 BF16 [M,5120]，down 与 up 均为 BF16 [5120,1536]。
out = dg.m2_mega_moe(x, ids, gates, down, up, *routed, *shared, buf,
                     low_latency=True, shared_input_stream=side,
                     situglu_betas=(10., 10.), w2_return_burst=False)
```

每卡 M 在 0～4096 且不超过注册容量。所有 rank 必须同序调用并显式选 `low_latency=True`，空 rank 也参与。每行 `ids[M,12]` 为 INT32 或 INT64，有效 ID 0～511 互异，-1 表示忽略。调用者负责保证该约束，热路径不做同步内容扫描。`gates[M,13]` 为 FP32 或 BF16，前 12 列在路由 Linear2 输入量化前生效，最后一列用于共享输出。返回 BF16 [M,model_hidden]，内部已完成升维与共享加权。使用融合入口时去掉 `shared_input_stream` 并传入 `fused_input_prepare=True`。同一个 SymmBuffer 按序复用，结束时等所有流和图回放完成后整组同步再 `buf.destroy()`。

## 内核审查位置

- [离线打包](deepgemm/deep_gemm/mega/w2.py) 将 K32 NZ 顺序的四个连续 256 字节向量按列压成一个向量。每卡两层路由权重载荷为 108 MiB，另有 13.5 MiB scale。
- [Ascend C SIMD](deepgemm/deep_gemm/include/deep_gemm/simd/w2_decode.hpp) 由 JIT 模板常量选择权重解包方式，INT2 与 MXFP2 使用独立缓存键。整数展开和原始寄存器查表都直接输出 E4M3 NZ，无需 FP4 中间缓冲或整层展开写回 GM。
- [设备主核](deepgemm/deep_gemm/include/deep_gemm/mega_moe.hpp) 的 `aiv0_w2_decode_pipeline` 使用三槽 16 KiB 预取、两槽 64 KiB 展开区和三槽 L1B。每个 N256 块按 K256 处理六次。AIV0、AIC 和 AIV1 使用相同调度参数，W2 关闭 W8 专用的 AIV0 激活协助。AIV1 交错推进拉取、激活和就绪行回传。可选的 `w2_return_burst` 仅在拉取完成且后处理本轮未前进时再尝试一次回传，沿用原来的发布、回收和最终归并屏障。
- [主机派发](deepgemm/csrc/jit_kernels/mega_moe.hpp) 固定 W2 的低延迟模板，1～64 行用行均衡，自动选择的 MXFP2 在本卡为空或有 65～1024 行时按目的卡回传，其余 M 沿用原调度。
- [双流入口](deepgemm/deep_gemm/mega/inference.py) 在主流降维及量化期间让辅流准备路由 ID、权重和共享输入，两流在专家主核前汇合。共享专家计算继续在融合主核内执行。
