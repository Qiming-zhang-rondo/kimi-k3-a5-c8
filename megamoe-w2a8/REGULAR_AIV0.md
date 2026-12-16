# 常规 MegaMoE W2A8 接入与复测

**先测 `twice4`。** 这是常规 GLM-4.5 专家形状的原生 Ascend C 融合算子。EP8，H=5120，I=1536，160 个路由专家，每卡 20 个，Top-8，SwiGLU，一个复制的 W8A8 共享专家。输入直接进专家，没有 M2 的额外降维和升维。已验证环境为 950DT、CANN 9.2.1、匹配的 PyTorch 与 torch_npu，单机 8 个 HCCL rank，每卡 32 个 AIC。

## 一次跑完精度与 D 对照

在 `megamoe-w2a8` 目录中执行。源码包包含依赖头文件，首次运行会编译本地扩展和设备内核。不要在已有打点的目录中做正式计时。

```bash
source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash run.sh cpu
bash run.sh build
bash tests/with_idle_ep8.sh bash tests/regular_retest.sh
```

上面的锁命令用于宿主机。在容器运行时，请从宿主机执行 `bash tests/with_idle_ep8.sh docker exec ...`，在容器内加载 CANN 并运行 `bash tests/regular_retest.sh`。宿主机的锁需与其他任务共用。独占分配的环境可直接运行复测脚本。脚本自身启动 8 个进程，无需外层 torchrun。

- 首先校验 18 组热点、稀疏、空卡路由。随后测旧版 `paired` 和新版 `twice4`。每轮都独立生成等值 W4A8 和 W8A8 对照。检查路由计数、输出逐元素一致、改输入回放和计时后的输出。
- 请回传 `results/regular-*/` 下的 `*.share.json.gz` 和 `*.summary.json`，同时注明 Git 版本、CANN 和 torch_npu 版本。确认每轮出现 `REGULAR exact`。计时含 BF16 动态量化、外部路由复制、跨卡通信、两个专家矩阵乘、激活、合并与共享专家，不含路由器打分、Top-K 选择和离线打包。
- 每卡 M=2～8，每档 5 颗种子。M=1 参与采集但不计入 35 组汇总。每组 6 种捕图顺序、36 个样本，每个样本先对 7 次回放取平均，再取八卡最大值。看 `overall.P50_reduction_vs_W4_pct`，逐组算 `100 × (1 − W2/W4)` 再取中位数。正值表示 W2 更快。

只做快速冒烟或补大批量时可分别使用下面两条命令。在空闲 EP8 上一次运行一条。

```bash
bash run.sh regular --task precision --w2-variant twice4 --sizes 2 8 --seeds 127 --share --output results/smoke.json
bash run.sh regular --task perf --w2-variant twice4 --sizes 512 1024 2048 4096 --seeds 3053 7879 --samples 24 --repeats 4 --share --output results/p.json
```

## 接入模型

先按 [regular_weights.py](tests/regular_weights.py) 和 [ep8_regular.py](tests/ep8_regular.py) 接通每个 rank。本例假定 HCCL 进程组已初始化，当前 NPU 已绑定到本 rank，权重已按本地专家顺序分好。所有 rank 必须以相同顺序参加调用，空卡也参与。

1. 载入时从原始行主序 MXFP2 权重重排一次。码本为 +0.5、+2、−0.5、−2，沿 K 每 4 个码打成一个 uint8，K32 UE8M0 每两个相邻指数装一个 int16。FC1 为 gate 后接 up。路由 FC1 的原始码张量为 [20,3072,1280]，FC2 为 [20,5120,384]。对应的 int16 scale 分别为 [20,3072,80] 和 [20,5120,24]。
2. `twice4` 和 `mul4` 都用五维 `mul` 布局。旧四维 `striped` 只用 `paired` 或默认 `auto`。两层都要从原始码重排，不能通过 reshape 换布局。只有旧布局且无原始码时先保留 `paired`。共享专家仍用相同的 W8 权重。
3. 以下 Python 片段展示集成位置。假定输入权重均在 CPU，`shared_fc1` 和 `shared_fc2` 为不带专家维的 E4M3 张量和 scale 对。用已编译的本仓库 `deepgemm` 目录作为 PYTHONPATH。模型加载时创建 buffer，图捕获前预热，推理结束、所有流同步后统一 `buf.destroy()`。

```python
import torch
import torch.distributed as dist
import deep_gemm as dg

def to_device(layers):
    return tuple(tuple(t.view(torch.uint8).to("npu").view(t.dtype) for t in pair)
                 for pair in layers)

routed = to_device(dg.transform_w2a8_weights(
    (q1, sf1), (q2, sf2), weight_format="mxfp2", layout="mul"))
shared = to_device(dg.transform_weights_for_mega_moe(
    shared_fc1, shared_fc2, mma_type="fp8xfp8+fp8xfp8", activation="swiglu"))
buf = dg.SymmBuffer(dist.group.WORLD, num_experts=160, num_topk=8,
    hidden=5120, intermediate_hidden=1536, num_shared_experts=1,
    num_max_tokens_per_rank=4096, mma_type=dg.MXFP2_W2A8,
    activation="swiglu", m2_projected=False)

@torch.no_grad()
def forward(x, ids, gates):
    # BF16 [M,5120], int64 [M,8], FP32 [M,8] on local NPU
    m = x.size(0)
    if m:
        dg._C._dynamic_mx_quant_into(x, buf.x[:m], buf.x_sf[:m], 1)
        buf.topk_idx[:m].copy_(ids)
        buf.topk_weights[:m].copy_(gates)
    y = torch.empty_like(x)
    dg.fp8_fp4_mega_moe(y, *routed, buf, *shared, activation="swiglu",
                       low_latency=True, w2_variant="twice4")
    return y
```

输入使用连续张量，0 ≤ M ≤ 4096。有效专家编号是全局 0～159，同一 token 的有效专家不重复，屏蔽位置填 −1。返回的 y 已含共享结果。不要重复加共享输出。真实模型需另做量化误差与任务指标回归，等值 W8 校验只验证实现。

## 设备实测与瓶颈

| 组别 | W2 对同轮 W4 的 P50 降幅 | P95 降幅 | P50 胜出 |
|---|---:|---:|---:|
| 原版 paired，D | −4.35% | −2.75% | 0/35 |
| twice4，同一批 D 输入 | −0.90% | +0.97% | 0/35 |
| twice4，另 5 颗 D 种子 | −0.83% | +0.13% | 1/35 |
| twice4，M=512～4096 | −0.03% | −0.07% | 4/8 |

另 5 颗 D 种子为 1069、3781、5827、9013、127。两组 D 都未取得对 W4 的稳定领先。各组用合成权重和均匀随机路由。大批量仍使用同一个低延迟内核。

**D 的差距主要来自 AIV0 向 Cube 供应权重的节奏。** 单块压缩数据从 W4 的 32 KiB 减到 W2 的 16 KiB，两者仍需把 64 KiB E4M3 写入 L1。twice4 使用离线重排、UB 内两次扫描和连续写出，保持一次全局读取、相同码本与 K32 scale。AIV1 沿用原有通信与激活工作。

| 诊断项，SYS_CNT 计数中位数 | W2 paired | W2 twice4 | W4 |
|---|---:|---:|---:|
| 首个 FC1 中 AIC MTE1 等 B Full | 153 | 134 | 129 |
| 第二个 FC2 任务中 AIC MTE1 等 B Full | 153 | 132 | 128 |
| 两次抽样中 AIV0 MTE3 等 B Empty | 0～1 | 0 | 0～1 |
| 最多路由块的核上，AIV0 相邻写发射间隔 | 407.26 | 387.85 | 384.08～384.49 |

每侧每格式每轮 10,368 个握手样本。一次只测每核原有的一处等待，另测同队列空事件并逐样本相减。FC1 取首个任务第 6～20 块，FC2 取第二个任务第 1～6 块，交换采样的奇偶核。两个方向观察不同核及不同轮次的槽位。MTE1 经 MTE2 转发至 S，MTE3 直接同步到 S。栅栏会排空队列，这些数用于判断等待方向，不可按块累加到整层，也不能当作 Cube 算力利用率。发射间隔来自独立的 window 版本，每次回放取路由块数最多的核，同数取中位数，然后汇总 81 次回放。

## 可选逐核打点

从未改动的组件目录生成独立源码树，正常构建没有打点和额外 workspace。以下命令按顺序使用同一组空闲 EP8。每个诊断版本都有 8192 字节额外前缀，不能与正常版本交换 buffer 或扩展。正式计时回到原始目录。

```bash
work=$(mktemp -d)
for mode in window edges fc2 inputs decode; do
  python3 tests/regular_trace_build.py "$work/$mode" --mode "$mode"
  for v in paired twice4; do
    bash "$work/$mode/run.sh" cycles --w2-variant "$v" --sizes 2 4 8 --seeds 1423 6301 9613 --samples 9 --share --output "$work/$mode-$v.json"
    python3 tests/regular_report.py "$work/$mode-$v.share.json.gz"
  done
done
```

`inputs` 对照 A 就绪和解码结果就绪，`decode` 对照 L0 空槽和压缩数据就绪。注意检查目标编译器反汇编，确认 SYS_CNT 之间保留了对应 wait 和同步指令。若指令被消掉，丢弃该组读数。
