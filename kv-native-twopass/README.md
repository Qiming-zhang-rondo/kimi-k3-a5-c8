# 12 月 14 日后续任务 · 接入 VA 并测服务性能

**单卡 B 版已完成 208 组配对。当前请切到 [glm/recent128-va-1214](https://github.com/Qiming-zhang-rondo/kimi-k3-a5-c8/tree/glm/recent128-va-1214) 分支，阅读该分支根目录 [AGENTS.md](https://github.com/Qiming-zhang-rondo/kimi-k3-a5-c8/blob/glm/recent128-va-1214/AGENTS.md) 和 [VA_TODAY.md](https://github.com/Qiming-zhang-rondo/kimi-k3-a5-c8/blob/glm/recent128-va-1214/VA_TODAY.md)。** 首次交付 `cc61e88`。在独立干净目录操作，不覆盖当前的测试结果或代码。

本轮需核对内网 VA 的实际写入和读取、接入 C4 + BF16 热环的小 T reader、确认真实回放命中并实测 TTFT、TPOT、吞吐。下方 `--b-task` 仅用于历史单算子复测，不能代替服务验证。仅使用已分配的空闲测试资源，禁止操作现有服务。

---

# 当前 GLM Recent-128 B 版任务

**先读 [根目录 AGENTS.md](../AGENTS.md)。** 当前分支用 Ascend C 验证 MXFP4 历史缓存和 BF16 热环。请在仓库根目录运行 `bash run-glm-ascendc.sh 0 0 --b-task`，示例卡号需按实际分配替换。验收以 `B_TASK_COMPLETE` 和原始结果为准。

<details>
<summary>历史资料 · 仅适用于旧 FP8 分支 glm/recent128-fp8-1214</summary>

# GLM Recent-128 · Ascend 950DT

目标是保留原始 TopK，让已经被选中的最近 128 个位置使用 FP8，其余位置使用 MXFP4。**当前发布的是独立的单层实验代码。CPU 测试已通过，A5 编译、精度和性能待实测。** 不需要安装本仓库、覆盖算子包、启动模型或重启服务。

**旧版 FP8 运行入口是 [hotkv/glm_a5.py](hotkv/glm_a5.py)**。仓库顶层的两个历史下载器锁定在旧提交，无法加载本分支的新候选。运行前请检查所在分支为 `glm/recent128-fp8-1214`。

## 在内网验证

在已授权的空闲 A5 测试卡上使用已安装 CANN、torch_npu、cann_ops_transformer、cloud_ops_turbo 和 Ascend Triton 的容器。先核对设备占用和容器映射。以下代码假设已进入仓库根目录，示例中的设备号需要对应实际分配。不要把生产服务使用的卡用于对照。

```bash
cd kv-native-twopass
npu-smi info
DEVICE=npu:0
PHYSICAL=0
OUT=$(mktemp -d /tmp/glm-fp8.XXXXXXXX)
echo "$OUT"
```

### 1. 先跑精度，复查 v4.2

```bash
python hotkv/glm_a5.py --device "$DEVICE" --physical-id "$PHYSICAL" \
  --rope-dim 64 --hits legacy,uniform,0 --variants v42,packed,dual \
  --timing none --output "$OUT/gate-r64"
```

`none` 仍然触发 JIT 编译、图捕获和四次重放检查，关闭的是计时。每个用例自动先跑纯 C4 W0 和原生 C4/C8 两遍 W128。可用 `--variants controls` 单独复现这两条路径。旧的合成用例优先选中最近 256 个位置，因此 W128 总能取满 128 个。零命中用例检查热分支是否正确归零。

### 2. 单遍读取与多核分片

```bash
python hotkv/glm_a5.py --device "$DEVICE" --physical-id "$PHYSICAL" \
  --rope-dim 64 --hits uniform,128 --variants s1,s2,s4 \
  --timing none --output "$OUT/gate-single"
```

每组输入先验证原生控制。遇到编译、数值或设备失败即停止，错误和已完成记录留在 `results.json`。不自动换算子。若只验证 NoPE，把 `--rope-dim` 设为 0，使用新的输出目录。R0 与 R64 需分别验收原生接口是否支持。

### 3. 同输入 NPU Graph 配对计时

```bash
for R in 64 0; do
  python hotkv/glm_a5.py --device "$DEVICE" --physical-id "$PHYSICAL" \
    --rope-dim "$R" --hits legacy,uniform,0,32,128 \
    --variants v42,packed,dual,s1,s2,s4 \
    --timing graph --warmup 20 --iterations 100 --repeats 10 --stages \
    --output "$OUT/paired-r$R" || break
done
```

- 查看 `summary.tsv` 的完整写入加读取时延。每个候选都在同一输入上分别与原生 W0、原生 W128 配对。`results.json` 保留每轮 AB/BA 顺序、NPU Event 原始时间、P50、P95、胜场及相邻候选对照。每轮样本是 100 次回放的单次平均耗时，P95 反映各轮均值的分布。
- 优先看 `timing.vs_w0.pipeline.median_paired_ratio`。它是每轮候选耗时除以同轮 W0 耗时，再取中位数。小于 1 表示本轮组内候选更快。不要用不同场次的绝对时间拼接比值。
- `read` 是已有缓存的读取，双遍路径用预分好的索引。`pipeline` 包含当步原生量化、写缓存、需要的动态分区、读取和归并。`--stages` 记录单独阶段，不能将分位数相加。最终复测可关闭分阶段采集。
- 可单独用 `--variants s4,s4db` 对比编译器多缓冲选项。是否生成双缓冲、Cube 与 Vector 是否重叠、负载长尾以及 UB 峰值均需结合 A5 编译信息与独立 profiling 检查。

### 4. 复用真实 TopK

```bash
python hotkv/glm_a5.py --device "$DEVICE" --physical-id "$PHYSICAL" \
  --input "$CASE_NPZ" --variants v42,packed,dual,s1,s4 \
  --timing graph --output "$OUT/capture"
```

`CASE_NPZ` 使用 [原始 BF16 MLA 导出格式](hotkv/kv_window_capture.py)。要求量化前的 Q 和完整 KV、逻辑 TopK、真实位置与 scale。禁止用反量化结果冒充原始 BF16。回放保留索引顺序和 `-1` 尾部填充，无重复、无未来位置。不会追加最近 token。只在内网保存真实样本和对应结果，勿上传本仓库。

## 本次具体改动

规格固定为 B1、K8192、Q4、TopK2048、H64、D512、R64 或 R0、page 128。原生量化注意力使用 `tile_size=128`。单遍候选按 128 个索引划分逻辑工作量，内部以 16 个 key × 16 个 head 处理，避免把整个 128 × 512 的解码结果同时留在片上。

| 选择项 | 当步处理 | 主要验证点 |
|---|---|---|
| w0 | 原生 MXFP4，单次读取，关闭统计 | 性能和量化误差基线 |
| native | C4 和 C8 独立写入，两次扫描、两次原生读取、统计量归并 | W128 对照 |
| v42 | 保持冷写，融合热写入和双扫描 | 重测原 v4.2 路径 |
| packed | 热写和单次整数前缀扫描 | 每行从两次前缀扫描变为一次 |
| dual | 同一内核写入 C4/C8 并完成单次扫描，仍调用两个原生量化器 | 减少独立打包和写入操作 |
| s1 | 两种格式融合写入，直接按原 TopK 选择解码器，在线归一化 | 不生成分区索引和分片中间量 |
| s2 / s4 | 沿 TopK 切 2 / 4 片，每片保存 FP32 最大值、指数和、未归一化分子，再统一归并 | 比较并行度与中间结果读写开销 |
| s4db | S4 显式请求编译器多缓冲 | 仅为实验选项 |

单遍指每个查询和 head 组只遍历一次选中的 KV。S2/S4 额外启动一个归并内核，不重读 KV。所有候选都在同一份原始 BF16 KV 上直接做两种量化。Q4 的四个窗口并集最多覆盖 131 个位置，所以热环按页分配 256 个槽，窗口判定仍为每行 128。

| 存储 | 数据与 scale | R64 每行 | R0 每行 |
|---|---|---:|---:|
| 冷区 | MXFP4 E2M1，每 32 个元素一份 E8M0 | 400 B | 272 B |
| 热区 | FP8 E4M3FN，每 128 个元素一份 FP32 | 656 B | 528 B |

R64 两份记录都保留 64 维 BF16 RoPE。读取时把量化值解码到 BF16 参与点积。历史分支 [sfa-cold-merge](https://github.com/Qiming-zhang-rondo/kimi-k3-a5-c8/tree/37bbc60f18ebfebf6b569845ec0a966da713136a)、[sfa-host-reduce-next](https://github.com/Qiming-zhang-rondo/kimi-k3-a5-c8/tree/8e1534ace21d9cf0bdc30a1b5136bd023d3ac6cc) 和 [sfa-batched-kvsplit-perf](https://github.com/Qiming-zhang-rondo/kimi-k3-a5-c8/tree/a6be921c0745067d5d36a1d169bb6d075406c594) 的相关 BF16 热环时延不纳入这里的 FP8 统计。

## 精度门禁和结果边界

1. 调用原生量化器后解码真实字节，用 FP64 数学计算生成 W0 和 W128 各自的参考。双遍路径另验纯 C4 拆分、零查询计数和分区结果。候选写入器需要通过整份缓存逐字节检查。
2. 对应格式参考的全局与最差查询行相对 L2 均须 ≤ 1%。双遍仅改变写入和分区时，与原生 W128 的差异还须 ≤ 0.1%。单遍会改变 P 的 BF16 舍入及累加顺序，另验纯冷读取，两项跨实现上限均为 1%。
3. 同一实现完整链路与已有缓存读取、图回放与即时执行均须 ≤ 0.1%。破坏私有缓存的当前槽后重放，要求所有缓存字节恢复。失败候选无有效计时。
4. `vs_bf16_math` 评估整条量化路径相对原始 BF16 输入的偏差，独立于算子正确性门禁。性能结论还需同时看这项误差是否改善。实验仅覆盖单层固定尾部查询，不覆盖连续请求调度、MTP 回滚、PD、端到端 TPOT 或整模得分。

## 已完成的 CPU 验证

[16 组合成输入](evidence/glm-cpu.json) 使用 seed 20261120。下表为近似量化后相对原始 BF16 数学参考的 L2。均匀随机样本四个查询分别命中 43、33、30、34 个热位置。

| 配置 | 热区平均命中数 | 热区平均注意力权重 | W0 | W128 |
|---|---:|---:|---:|---:|
| R64 旧合成 | 128 | 6.259% | 0.104090 | 0.099062 |
| R64 均匀随机 | 35 | 1.704% | 0.103538 | 0.101901 |
| R64 零命中 | 0 | 0% | 0.101197 | 0.101197 |
| R0 旧合成 | 128 | 6.270% | 0.103243 | 0.098166 |
| R0 均匀随机 | 35 | 1.710% | 0.102696 | 0.101059 |

另用 CPU 解释执行单遍内核函数体，覆盖 R64/R0、全冷/混合、S1/S2/S4 共 [12 组全规格结果](evidence/glm-ast.json)。相对各自解码后 FP64 参考的最差单行 L2 为 0.0967%。该检查模拟地址和数值计算，未执行 A5 编译器。没有真实热区命中率或设备时延结论。

```bash
python hotkv/glm_cases.py --rope-dim 64,0 --hits legacy,uniform,0,1,32,64,127,128 \
  --seed 20261120 --output "$OUT/cpu.json"
GLM_CPU_FULL=1 python -m unittest discover -s tests -p 'test_glm*.py'
```

本地全量回归用完整 Git 历史和 CPU 版 PyTorch、NumPy。命令为 `GLM_CPU_FULL=1 python -m unittest discover -s tests`。旧 BF16 下载器的校验测试读取其锁定提交的文件，下载清单保持原样。

## 回退和定位

直接切换 `--variants` 即可缩小对照范围，`controls` 仅保留两个基线。此入口只使用独立缓存，退出即释放，不修改已安装的算子。每次运行使用新的输出目录。下列版本可在独立克隆中按提交读取。

| 提交 | 内容 |
|---|---|
| `8ccd0d4` | main 原始版本 |
| `72b9971` | 输入生成及 CPU 模拟 |
| `0513519` | 布尔存在标志显式判断，覆盖 uint8 模拟 |
| `f75367e` | 热写入与双写入的单次扫描 |
| `cdcc00c` | 图重放校验及交替配对计时 |
| `14d2472` | 单遍与 Split-KV 算子 |
| `415a600` | 内网运行入口与门禁 |

</details>
