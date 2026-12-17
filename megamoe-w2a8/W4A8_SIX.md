# 六路 W4A8 MegaMoE Decode

显式选择 `w2_variant="six"`。这里沿用已有变体参数，实际权重是 W4。原 W4A8 的 `base`、W2A8 的打包和自动选择均保留。实现采用原生 Ascend C，面向 950DT 上常规 GLM 专家形状。六路分解的思路来自[清程极智的昇腾 950 推理方案介绍](https://m.aitntnews.com/newDetail.html?newId=32212)。以下编码、存储和同步由本仓库实现。

## 六路如何计算

对每个有限的 E4M3FN 激活字节，令 `d0…d5` 为六个 E2M1 值，使用下面的分解。外层 K32 的 UE8M0 缩放保持原值。

```text
x = d0 / 256 + d1 / 32 + d2 / 4 + 2 d3 + 16 d4 + 128 d5
```

每个元素最多两个分量非零。六行一起进入 Cube，共用一个 FP4 权重块。两层路由 GEMM 都如此处理。每次 FIX 最多返回 8 个 token 的 48 行 FP32。AIV0 先对分量乘权、成对相加，再转一次 BF16。分解可精确还原有限 FP8 的数值，浮点点积与归约顺序会影响最终 BF16。

```mermaid
flowchart LR
  X["BF16 输入和给定的 Top-8"] --> P["融合准备<br/>MXFP8 量化、路由复制"]
  P --> M["AIV0 建立索引"]
  M --> D["AIV1 分发<br/>收到一行 A8 后拆六路"]
  P --> S["共享专家<br/>W8A8"]
  D --> C1["Cube FC1<br/>六行共用 W4"]
  W1["原生 NZ 权重<br/>五级 L1 预取"] --> C1
  C1 --> V1["AIV0 归约<br/>SwiGLU、门控、量化并再拆六路"]
  V1 --> C2["Cube FC2<br/>六行共用 W4"]
  W2["原生 NZ 权重<br/>五级 L1 预取"] --> C2
  C2 --> V2["AIV0 归约并写回"]
  V2 --> T["AIV1 回传"]
  T --> R["Combine 输出 BF16"]
  S --> R
```

- **分发与回传**沿用稀疏行轮转，只让有任务的核发布进度。跨卡仍传一份 FP8 激活与缩放。路由 FC2 的计数在 MTE3 写回后发布。AIV1 继续负责共享专家的后处理和通信。
- **存储**以一个 256 行的激活块为单位。六路数据最多占原来的 192 行，复制后的缩放占 12 行。相较单份 FP8，本地激活中间数据增加，现有环形区能容纳，无需另建六份专家权重。
- **流水**使用五组 L1 A/B 槽，每组 12 KiB + 64 KiB。两组缩放缓冲各 47.5 KiB，合计占 475 KiB。FC1 一轮加载全部 80 对缩放。L0 双缓冲，FIX 与 AIV0 通过两个 UB 槽交接。共享专家在 M≤8 时复用权重缓存提示。
- **边界**每个 rank 0～8 个源 token，Top-8 中每个有效专家 ID 对同一 token 只出现一次，掩码用 -1。每个 EP8 热专家最多收到 64 行，按每 8 行一组重用上述流水。切换变体须所有 rank 一致。外部路由需满足这些条件，内核不做去重。

## 接入

使用 H=5120、I=1536、20 个本地专家、一个 W8 共享专家和 SwiGLU。常规路径不做 M2 投影，不含路由器打分和 Top-K 选择。模型加载时从原始 E2M1 权重分别打包两层。输入是 `int8[E,N,K/2]`，偶数 K 在低半字节。每两个 K32 的 UE8M0 缩放合为一个 `int16`。FC1 的 N=3072，依次放 gate、up，FC2 的 N=5120。六路原生 K64 布局保留缩放原值，禁止复用原版 W4 的打包结果或加 6 的指数。

```python
import torch
import deep_gemm as dg

# EP8 已初始化。raw_fc1 等各为 (weight, scale)，放在本地 NPU。
w4 = "fp8xfp4+fp8xfp4"
routed = dg.transform_weights_for_mega_moe(
    raw_fc1, raw_fc2, mma_type=w4, w2_variant="six")
shared = dg.transform_weights_for_mega_moe(
    shared_fc1, shared_fc2, mma_type="fp8xfp8+fp8xfp8")
buf = dg.SymmBuffer(group, num_experts=160, num_max_tokens_per_rank=256,
                    num_topk=8, hidden=5120, intermediate_hidden=1536,
                    num_shared_experts=1, mma_type=w4, activation="swiglu")

def decode(x, expert_ids, gates):
    # x BF16[M,5120]，expert_ids int64[M,8]，gates FP32[M,8]，均连续
    m = x.size(0)
    if m:
        dg._C._regular_prepare_into(x, expert_ids, gates, buf.x[:m], buf.x_sf[:m],
                                    buf.topk_idx[:m], buf.topk_weights[:m])
    y = torch.empty_like(x)
    dg.fp8_fp4_mega_moe(y, *routed, buf, *shared, activation="swiglu",
                       low_latency=True, w2_variant="six")
    return y
```

所有图回放完成并同步后再调用 `buf.destroy()`。切回原版时从原始权重重新以 `base` 打包并同步切换调用参数。单卡本地缓冲的构造见 [regular_local.py](tests/regular_local.py)。

## 复测

已加载 CANN 环境并安装匹配的 PyTorch 与 torch_npu 后，在本目录执行。首次运行会编译扩展并 JIT。计时用未插桩的内核。

```bash
bash run.sh cpu
W2_PROBE_REGULAR=1 W2_PROBE_EP=8 W2_PROBE_CAPACITY=256 \
  W2_PROBE_VARIANTS=six,w4,w8,zipflow bash run.sh compile

# 单卡。先确认设备空闲，只暴露分配到的一张卡。
bash run.sh sixlocal --sizes 1 2 3 4 5 6 7 8 --patterns uniform \
  --seeds 9013 1423 6301 --samples 36 --repeats 7 \
  --max-row-error 1e-5 --output results/six-uniform.json
bash run.sh sixlocal --sizes 1 2 3 4 5 6 7 8 --patterns hot sparse \
  --seeds 9013 1423 6301 --samples 36 --repeats 7 \
  --max-row-error 1e-5 --output results/six-stress.json

# EP8。准备好 HCCL 环境，在八卡独占窗口运行。主机与其他任务共用同一锁。
NPU_EP8_LOCK=/tmp/npu121.lock bash tests/with_idle_ep8.sh \
  bash run.sh sixep8 --sizes 1 2 4 8 --patterns uniform hot sparse zero \
  --seeds 9013 1423 6301 --samples 36 --repeats 7 \
  --max-row-error 1e-5 --output results/six-ep8.json
```

第一次 EP8 验证可以加 `--eager-only` 只比精度。若使用容器，应在宿主机运行 `with_idle_ep8.sh`，其后接前台容器启动命令。EP8 校验逐源接收计数按专家求和后的结果，取最慢 rank 的时间。重点检查 rank 0 无本地输入、跨卡热点专家 64 行、无效路由、回放时切换输入。EP8 已通过离线编译、链接与混合核元数据检查，尚无八卡实测结论。

精度参考使用同一套合成 E2M1 权重的等值 W8A8 展开，覆盖 16 个编码。缩放因子按 K32 随机生成。原 W4 始终要求逐元素相等。六路不传 `--max-row-error` 时也要求逐元素相等，适合排查。上述命令显式放宽到性能筛选阈值，行误差定义为 `sum((y-ref)^2) / max(sum(y^2+ref^2), 1e-30)`。非有限值、路由计数错误或同一路径回放偏离即时执行都会使测试失败。该阈值不代表模型验收标准。

## 950DT 单卡结果

CANN 9.2.1，EP1，H=5120，I=1536。每个 M 与路由分布使用三颗种子。每组轮换捕图和计时顺序，36 个样本，每样本 7 次图回放。包含融合输入准备、本地分发、两层路由 GEMM、中间激活、共享专家、回传与合并。各列延迟为三个种子的中位数，单位 µs。降幅先按相同种子计算 `1 - six/base`，再取中位数。

| M | 原 W4 P50 | 六路 P50 | 原 W4 P95 | 六路 P95 | 配对 P50 降幅 |
|---:|---:|---:|---:|---:|---:|
| 1 | 59.92 | 50.17 | 60.67 | 51.01 | 16.14% |
| 2 | 88.38 | 70.41 | 89.12 | 71.35 | 20.33% |
| 3 | 91.11 | 74.11 | 98.56 | 79.47 | 19.11% |
| 4 | 105.84 | 84.05 | 106.52 | 85.00 | 20.54% |
| 5 | 111.66 | 89.61 | 112.90 | 90.64 | 19.35% |
| 6 | 111.84 | 90.62 | 112.61 | 91.69 | 18.98% |
| 7 | 114.25 | 92.98 | 114.91 | 93.95 | 18.41% |
| 8 | 114.34 | 93.47 | 115.15 | 94.08 | 18.20% |

均匀路由 M=2～8 的 21 组 P50 降幅中位数为 **18.98%**，范围 17.94%～20.98%。P95 降幅中位数为 18.88%。原始输入最大行误差为 1.85×10⁻⁷。更新输入和路由后，最大行误差为 8.53×10⁻⁶，超过 10⁻⁶。六路无法保证整层 BF16 逐元素一致。

热点路由 M=2～8 的 P50 降幅中位数为 17.23%，M=8 为 14.37%。热点 M=7、种子 9013 的 P95 从 63.25 增至 64.20 µs。稀疏路由 M=2～8 的 P50 降幅中位数为 18.82%。稀疏 M=1 的唯一一行全部掩码，只剩共享专家。三类路由共 72 组，通过了计数和同版本换输入、还原、计时回放的一致性检查。

**误差复查**选择均匀路由 M=8、种子 1423，在更新输入的回放条件下重算。FC1 输入的 327,680 个有效值和缩放均对齐。FC2 输入的 98,304 个有效值中有一处从 −88 变到 −96，缩放不变。该处 FC1 的 up 通道在 FP64 下得到 −13.968749523162842，按六路 FP32 归约后为 −13.96875，恰好是两个相邻 BF16 值 −13.9375 和 −14 的中点。这个样例说明了第一层舍入差异如何传到下一层量化。真实模型仍需做精度验收。

**选型对照**只看 M=2、4、8 的 9 组均匀路由，以各版同轮原 W4 为基线。三组 L1 槽配双缩放缓冲时 P50 降幅中位数为 18.99%。改成两组槽并一次搬完整行激活后降到 10.88%，已回退。五组槽为 20.04%，六组槽需要切成两批加载 FC1 缩放，结果为 19.67%。保留五组槽。此处为选型数据，最终结果以覆盖 M=1～8 的表为准。

完整图回放样本、路由计数与精度记录见[均匀路由](../evidence/six-ep1-uniform.json)和[热点与稀疏路由](../evidence/six-ep1-stress.json)。测量使用同步到独立目录的源码，记录中的 `revision` 为 `archive`，两份数据的 `source_id` 相同。
