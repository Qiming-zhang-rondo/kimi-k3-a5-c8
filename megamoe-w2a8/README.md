# M2 MegaMoE W2A8 Decode · Ascend 950DT EP8

本版优先使用项目自定义 MXFP2。两个路由专家矩阵在 HBM 保持 2 bit，AIV0 在片上直接展开为 E4M3，Cube 做 MXFP8 × MXFP8，AIV1 负责 Dispatch、激活量化和回传。共享专家用 W8A8，两个投影用 BF16。此目录是独立算子和测试工程，未修改仓库现有 K3 服务或 KV Cache 路径。

已通过 16 项 CPU 检查与 dav-3510 的 12 组离线编译、链接和 AIC/AIV 元数据检查。主机扩展已在 CANN 9.2.1 和 9.3 两套环境完成构建、动态加载与 Python 绑定检查。尚未执行 NPU 跨卡精度、图重放或时延验证。实际 checkpoint 的编码和 scale 仍需核对。

## 离线验证和构建

将整个 `megamoe-w2a8` 目录带入内网即可。构建所需的 DeepGEMM、DeepJIT 和 magic_enum 源码已固定在 [deepgemm](deepgemm/UPSTREAM.md)。运行器不访问网络，不安装或替换环境中的 deep_gemm。

构建主机扩展需要 Linux aarch64、CANN 工具链及配套 HCCL、Python 3.10+、torch、torch_npu、setuptools 和支持 C++20 `<format>` 的宿主编译器。先加载机器上的 CANN 环境。未设置 `CC` 和 `CXX` 且系统编译器缺少 `<format>` 时，脚本会在 aarch64 上优先选用 CANN 自带的 HCC 和对应的 libstdc++，仅在本次脚本进程内生效。为便于上游 JIT 调用编译器，解压目录避免空格。

```bash
cd megamoe-w2a8
bash run.sh cpu
bash run.sh compile
bash run.sh build
```

- `cpu` 只需 CPU PyTorch 和 C++20。测试实际 SIMD 解包和 AIV0 代码，用同步内存操作模拟搬运和事件，比较 32 个核的供数与计算顺序。该测试无法验证片上并发、设备编译或跨卡可见性。
- `compile` 仅需 Python 标准库和 CANN 工具链。提取主机 JIT 的源码模板，按 M=64、65、129，MXFP2、INT2 和两种回传策略离线生成 12 个特化。检查 Bisheng 编译、链接及混合核元数据，详情见 `.run/offline/*/summary.json`。不加载内核，不初始化设备。
- `build` 构建本目录的 Python 主机扩展。结果位于 `deepgemm/build`、`deepgemm/deep_gemm/_C*.so` 和 `.run/`。运行时仍会在首次调用时 JIT。

### CANN 9.2.1 主机扩展兼容

如果之前构建时找不到 `aclnnop/aclnn_gemm_syrk.h`，更新代码后在 `megamoe-w2a8` 目录执行 `bash run.sh build` 即可单独复查主机扩展。该步骤不启动服务或 EP8 任务。成功时最后一行以 `Host extension built.` 开头。

构建使用当前 `ASCEND_HOME_PATH` 指向的工具包检测头文件，日志会显示所选路径。

| 构建日志 | `batched_syrk` 的实现 |
| --- | --- |
| `batched_syrk backend: ATen bmm` | 缺少 SYRK 头文件时采用批量矩阵乘法计算完整的 A × Aᵀ，保留 Python 入口 |
| `batched_syrk backend: aclnnGemmSyrk` | 使用工具包提供的原生 SYRK，按声明选择参数 |

两种构建都使用同一套 MXFP2 Decode 内核。MegaMoE 不调用 `batched_syrk`。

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
| 共享 Linear1 | [6144,3072] E4M3 | [6144,48] |
| 共享 Linear2 | [3072,3072] E4M3 | [3072,48] |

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
                    mma_type=w2, activation='situglu', m2_projected=True)
routed = dg.transform_weights_for_mega_moe((q1, sf1), (q2, sf2),
                                          mma_type=w2, activation='situglu')
routed = tuple(tuple(t.npu() for t in pair) for pair in routed)
shared = dg.transform_weights_for_mega_moe((sw1, ss1), (sw2, ss2),
                                          mma_type='fp8xfp8+fp8xfp8', activation='situglu')
shared = tuple(tuple(t.npu() for t in pair) for pair in shared)
side = torch.npu.Stream()  # 在图捕获前创建并保留

# 每次前向。x 为 BF16 [M,3072]，down 与 up 均为 BF16 [3072,1536]。
out = dg.m2_mega_moe(x, ids, gates, down, up, *routed, *shared, buf,
                     low_latency=True, shared_input_stream=side,
                     situglu_betas=(10., 10.), w2_return_burst=False)
```

每卡 M 在 0～4096 且不超过注册容量。所有 rank 必须同序调用并显式选 `low_latency=True`，空 rank 也参与。每行 `ids[M,12]` 为 INT32 或 INT64，有效 ID 0～511 互异，-1 表示忽略。调用者负责保证该约束，热路径不做同步内容扫描。`gates[M,13]` 为 FP32 或 BF16，前 12 列在路由 Linear2 输入量化前生效，最后一列用于共享输出。返回 BF16 [M,3072]，内部已完成升维与共享加权。使用融合入口时去掉 `shared_input_stream` 并传入 `fused_input_prepare=True`。同一个 SymmBuffer 按序复用，结束时等所有流和图回放完成后整组同步再 `buf.destroy()`。

## 内核审查位置

- [离线打包](deepgemm/deep_gemm/mega/w2.py) 将 K32 NZ 顺序的四个连续 256 字节向量按列压成一个向量。每卡两层路由权重载荷为 108 MiB，另有 13.5 MiB scale。
- [Ascend C SIMD](deepgemm/deep_gemm/include/deep_gemm/simd/w2_decode.hpp) 的查表值由 JIT 模板常量决定，INT2 与 MXFP2 使用独立缓存键。寄存器查表直接输出 E4M3 NZ，无需 FP4 中间缓冲或整层展开写回 GM。
- [设备主核](deepgemm/deep_gemm/include/deep_gemm/mega_moe.hpp) 的 `aiv0_w2_decode_pipeline` 使用三槽 16 KiB 预取、两槽 64 KiB 展开区和三槽 L1B。每个 N256 块按 K256 处理六次。AIV0、AIC 和 AIV1 使用相同调度参数，W2 关闭 W8 专用的 AIV0 激活协助。AIV1 交错推进拉取、激活和就绪行回传。可选的 `w2_return_burst` 仅在拉取完成且后处理本轮未前进时再尝试一次回传，沿用原来的发布、回收和最终归并屏障。
- [主机派发](deepgemm/csrc/jit_kernels/mega_moe.hpp) 固定 W2 的低延迟模板，M≤64 用行均衡，65～128 用按目的卡回传，其余 M 走普通低延迟调度。这些边界沿用 M2 分支，尚未按 W2 性能重新选点。
- [双流入口](deepgemm/deep_gemm/mega/inference.py) 在主流降维及量化期间让辅流准备路由 ID、权重和共享输入，两流在专家主核前汇合。共享专家计算继续在融合主核内执行。
