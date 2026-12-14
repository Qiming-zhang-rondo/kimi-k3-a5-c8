# 12 月 14 日后续任务 · 接入 VA 并测服务性能

**单卡 B 版已完成 208 组配对。当前请切到 [glm/recent128-va-1214](https://github.com/Qiming-zhang-rondo/kimi-k3-a5-c8/tree/glm/recent128-va-1214) 分支，阅读该分支根目录 [AGENTS.md](https://github.com/Qiming-zhang-rondo/kimi-k3-a5-c8/blob/glm/recent128-va-1214/AGENTS.md) 和 [VA_TODAY.md](https://github.com/Qiming-zhang-rondo/kimi-k3-a5-c8/blob/glm/recent128-va-1214/VA_TODAY.md)。** 首次交付 `cc61e88`。在独立干净目录操作，不覆盖当前的测试结果或代码。

本轮需核对内网 VA 的实际写入和读取、接入 C4 + BF16 热环的小 T reader、确认真实回放命中并实测 TTFT、TPOT、吞吐。下方 `--b-task` 仅用于历史单算子复测，不能代替服务验证。仅使用已分配的空闲测试资源，禁止操作现有服务。

---

# GLM Recent-128 · Ascend 950DT 单遍读取实验

## 本轮先跑 B 版，给内网 Agent 的入口

**任务说明见 [AGENTS.md](AGENTS.md)。** 在 `glm/recent128-b-overlap-1214` 分支，先用 `npu-smi info` 确认已分配的空闲内网 A5。从仓库根目录执行以下命令。两个 0 分别替换为实际逻辑卡号和物理卡号。

```bash
bash run-glm-ascendc.sh 0 0 --b-task
```

- 脚本锁定 B 版五个优化候选，编译一次，覆盖 K4096 和 K8192、R64 和逻辑 R0、四组热命中。末行出现 `B_TASK_COMPLETE world=1 pipeline_pairs=208` 后，取 `Output` 目录下的 `b-summary.tsv` 和原始 JSON。漏测、错用 FP8、精度失败或缺少配对计时均不可报完成。
- [上次内网实测](https://github.com/Qiming-zhang-rondo/kimi-k3-a5-c8/commit/77ad861db49a6f6fc797e30a598b5d38f2db6221) 的 K4096 基础 B 读取为 48.82 µs，含写入为 60.53 µs。该摘要没有 Bstore、Bearly、Bdirect、Bdual 或 Bfull 的数据。本轮需用同一输入重新配对。
- 本任务只覆盖单算子。另有同机两卡或四卡可测 HCCL 时，按下文“跨卡单独测”运行。单卡结果不包括跨卡通信。
- `--b-task` 自带测试配置，不接受追加参数。单独验证自定义输入和历史基线的命令见文末。

## B 版对照设计

历史用 MXFP4，最近 128 个 token 命中时用 BF16。固定已有 TopK，不修改稀疏选择。默认 4 分片。`uniform` 用随机可见位置，`128` 把 128 个热行打散，`legacy` 用有序的连续热行，`0` 只命中历史 KV。实采输入改用 `--input capture.npz`，长度匹配 `--keys`，不加 `--hits`。每次生成独立目录。

| 版本 | 变化 | 同轮重点对照 |
|---|---|---|
| A、B | 原纯 C4 和原 C4 + BF16 | 记录当前机器的真实基线 |
| Bstore | 4 行 BF16 KV、RoPE、位置和 epoch 用一次 Ascend C 调用发布，C4 用连续写回 | 与 B 比整条链路 |
| Bearly | 在 Bstore 上合并元数据等待，提前发起热行 DMA，冷行向量反量化可与之重叠 | 与 Bstore 比 read |
| Bdirect | 使用 Bearly 读取，单流直接打包到目标 C4 页 | 与 Bearly 比少一次缓存拷贝的影响 |
| Bdual | 与 Bstore 同样的工作，C4 打包移到辅流 | 与 Bstore 比双流收益 |
| Bfull | 与 Bearly 同样的工作，C4 打包移到辅流 | 与 Bearly 比重叠收益，与 Bdirect、B、A 比实用价值 |

```text
Bfull  当前 4 行 BF16 KV 已就绪
       主流   ├─ 发布 BF16 热环 ── 单遍 Attention ── FP32 分片归并 ──┐
       辅流   └─ MXFP4 量化 ── 打包到私有区 ────────────────────────┤
       主流                                                        └─ 写回 4 行 C4
```

单流和双流使用相同输入、页表、量化器及缓存格式。每个查询能看到的新行都落在自己的 128 窗口内。辅流只写私有暂存区，主流等读、写两侧结束后才提交 C4。该方案只覆盖单请求、单 bank、容量 256、4 行有效连续尾部、K 为 4096 或 8192 的私有缓存。其他流或 KV connector 提前读取新 C4 行会破坏前提，接框架必须把可见性通知放在提交之后。脚本不修改框架、已安装算子或服务。

[热环写入](experimental/single_pass/glm_b_store.asc) 将 4 行共 4672 字节按载荷、标签顺序发布。[读取入口](experimental/single_pass/glm_b_early.asc) 记录命中行，减少稀疏命中时的扫描。连续且全热的 32 行可把 RoPE 的 DataCopyPad 从 32 条合成 4 条，字节量不变。混合、跨环和乱序都保留逐热行搬运。数据搬运与向量计算的同步仍然分别保留。减少指令不保证加速。

### 跨卡单独测

旧框架 [NativeProducer](https://github.com/Qiming-zhang-rondo/kimi-k3-a5-c8/blob/91bab1db7e36aab76df7332ca34aff1392a7bee7/framework_integration/sfa_recent128/native_runtime.py#L57-L61) 的普通 TP 已有完整 KV。仅在 DSACP 且 TP 大于 1 时，[BF16 热环汇聚](https://github.com/Qiming-zhang-rondo/kimi-k3-a5-c8/blob/91bab1db7e36aab76df7332ca34aff1392a7bee7/framework_integration/sfa_recent128/native_cp.py#L213-L232) 才有额外的跨卡通信。下面是独立 HCCL 实验，按 rank 切分新增的 4 行 KV，每卡重复执行相同 Q4。不能据此推算实际 DSACP 的本地查询分配、框架调度或整模吞吐。

```bash
bash run-glm-ascendc.sh tp 0,1 --b-task
```

只对已明确分配且确认空闲的同机两卡或四卡运行。映射非默认时，现有容器的 `ASCEND_RT_VISIBLE_DEVICES` 必须与传入物理卡清单顺序完全一致。默认 HBM 占用上限 2048 MiB。若内网设备已确认有系统预留，可用 `GLM_IDLE_HBM_MB` 指定已核实的空载值，上限 8192 MiB。超过 2048 MiB 必须同时有明确的空进程提示。健康、利用率、进程和剩余 HBM 检查始终生效。

| 版本 | 通信与计算顺序 |
|---|---|
| Bcomm | 汇聚 BF16 并等待，本地打包 C4，汇聚 C4 并等待，再写热环、读 Attention 和提交冷缓存 |
| Bhide | 汇聚 BF16 时打包本地 C4，汇聚 C4 时写热环并读 Attention，提交前等待完成 |
| Bone | 仅汇聚 BF16，每卡用刚写入热环的连续数据重新打包 4 行 C4，省去第二次集合通信 |

前两组通信顺序、字节数、计算和数据一致，两个 AllGather 的完整输出分别为 4608 和 1600 字节。Bone 的计算量变化，单独看总时间。标准通信任务只跑 K8192，按 R64/R0 和 128/随机命中做四组实验。每个 rank 在 `k8192/rankN/` 输出结果，配对计时按每轮每一侧的最慢卡统计，跨卡检查在计时外。不同 rank 的输入、动态库和配置必须一致。

### 判断收益与回退

标准任务先看 `b-summary.tsv`。每行给出同轮 pipeline 对照，按长度、逻辑 RoPE 和命中分布分开。原始读写明细见 `k4096/` 和 `k8192/` 下的 `results.json` 与 `summary.tsv`。B 候选与同分片原 B 的输出、Graph 与 eager 的输出，整体和最差查询的相对 L2 都须不超过 0.1%。另核对解码参考、旧 epoch 拒绝、破坏暂存与目标槽后重放、缓存逐字节恢复。任一候选失败即停止该 case，不发布其计时。双流或 HCCL 捕获不受支持时也不改用 eager 计时。

- `median_saved_us` 是每轮基线减候选再取中位数，正值表示节省时间。优先读 pipeline，再对照 P95、胜场与不同热命中分布。双流若慢于 Bdirect，保留单流更合适。
- 用实际设备时间线确认通信掩盖。对同一 rank 的单次完整回放，选定设备侧 HCCL 和计算轨道，必要时用名称过滤掉同步、等待和无关事件。以下数字仅示范参数，替换为实际导出 JSON 的值。
- `--b-suite serial` 只测单流候选。自定义 Graph 计时默认 `--b-suite overlap`。需要原 A/B/C 时显式传 `--b-suite abc`。原始版本保留在 `glm/recent128-ascendc-1214`。本轮调度代码见 [glm_b_overlap.py](kv-native-twopass/hotkv/glm_b_overlap.py)。

```bash
python3 kv-native-twopass/hotkv/glm_b_trace.py trace.json --pid 42 \
  --hccl-tids 5,6 --compute-tids 7,8 --start-us 1000 --end-us 1100
```

工具只读取 Chrome JSON 中的 X 事件，各类区间先去重，再算交集。`hccl_overlap_fraction` 是通信时间中与计算重叠的比例。`exposed_hccl_us` 是没有与所选计算重叠的通信时长。两者都不能替代 Graph 的端到端配对结果。不要选择 CPU 发射轨道。

---

## 附录 · 自定义实验和旧 A/B/C 对照（不计入 B 任务验收）

在原始 TopK 上比较最近 128 个 token 的三种读取方式。三组共用输入、页表、历史 C4 字节和 softmax scale，FP8 热行直接从原始 BF16 KV 量化。每个查询按自己的绝对位置判断窗口。测量时固定输入，四个查询行全部有效。

| 组 | 历史 KV | 命中最近 128 个位置时 | 目的 |
|---|---|---|---|
| installed_W0 | MXFP4 | MXFP4 | 已安装的 cloud_ops_turbo 单遍基线 |
| A | MXFP4 | MXFP4 | 相同 NoPack 和 Split-KV 调度下的纯 C4 基线 |
| B | MXFP4 | BF16 | 热环精度对照 |
| C | MXFP4 | E4M3FN，每 128 维一个 FP32 scale | FP8 独立对照 |

设备侧统一指定 C4 E2M1、E8M0、32 维分块、rint、`scale_alg=2`、`dst_type_max=7.0`。不支持该配方时直接报告错误。B1、KV8192、Q4、64 头、D512、TopK2048、Tile128。R0 保留原始 scale，物理 RoPE 槽补零到 64 维。该结果只能说明逻辑 NoPE 行为，不能估算去掉 RoPE 存储和计算后的速度。

### 仅复测原 A/B/C

复用含 CANN ASC、CMake、torch_npu、cann_ops_transformer 和 cloud_ops_turbo 的匹配容器。使用现有 ASCEND_HOME_PATH 和 ASC_DIR 或 CMAKE_PREFIX_PATH。脚本不安装软件，不重启服务。前两个参数依次为容器的逻辑卡号与 npu-smi 的物理卡号，示例假定二者均为 0。脚本在编译前和运行前检查空闲状态，不能代替现场资源分配。

```bash
bash run-glm-ascendc.sh 0 0 --b-suite abc --timing graph --splits 4,2
```

默认覆盖 R64 和 R0，每种维度各测均匀随机 TopK、固定 128 个热命中和零热命中。可用以下命令单独验证原始采集，保留原始顺序、有效前缀、尾部填充和 scale。只接受本实验固定规格。去掉 `--timing graph` 仍做 Graph 精度验证，省略计时。

```bash
bash run-glm-ascendc.sh 0 0 --b-suite abc --input /path/to/capture.npz --timing graph
```

脚本输出新的临时目录，保留 configure.log、build.log、run.log、results/results.json 和 results/summary.tsv。短测可加 `--rope-dim 64 --hits uniform --iterations 20 --repeats 4`。若未安装外部基线，显式加 `--skip-installed` 只比较 A/B/C。缺少外部基线时无法声称已追平已安装纯 C4 算子。

### 如何读结果

1. 先看每个 case 的 status。精度不通过时停止该次运行，失败 case 不发布性能数据。
2. L2_decoded 检查内核输出与实际缓存字节解码后 FP64 参考的一致性。整体和最差查询的相对 L2 都须不超过 1%。L2_BF16 衡量与原始 BF16 输入的 FP64 参考之差，含量化损失。
3. 对每组故意将 epoch 置为失效，逐查询核对命中告警。恢复后检查无告警。Graph 先回放四次，再破坏输出、部分和及当前写入槽，验证回放确实执行并恢复所有目标字节。回放与 eager 整体和逐查询误差门限为 0.1%。
4. read 包括读取、Attention 和必要的分片归并。pipeline 还包含当前四个 token 的量化、打包、写缓存及热环标签。两者均不含初始缓存构建、Q 投影、TopK 选择、服务调度。外部 W0 用预先合并的 Q，A/B/C 从两份 Q 直接读，均无计时区内的 Q 拼接。原 A/B/C 写入由 torch_npu 原生量化和张量操作组成。
5. 每对 AB/BA 交替计时。每轮用 NPU Event 测多次 Graph 回放的平均耗时，P50/P95 为各轮均值的分位数。median_ratio 是同轮候选耗时除以基线耗时的中位数。记录输入与动态库 SHA256、命中数和热区 softmax 质量，按实验条件分别比较。

## 实现与回退

- [设备代码](experimental/single_pass/arch35/kv_quant_sparse_flash_attention_service_vector_mla.h) 在命中行跳过 C4 搬运，读 512 个 FP8 值、4 个 FP32 scale 和 16 字节填充。RoPE 单独保留 BF16。热行解码直接写入片上 NZ 布局。四个窗口覆盖 131 个位置，热环容量取 256。按 TopK 列拆成 2 或 4 个分片，用共享的在线 softmax 和 FP32 状态归并。
- [构建配置](experimental/single_pass/CMakeLists.txt) 默认按 32 行加载，FP8 显式 UB 申请估算 258304 字节，实际余量需以编译器为准。资源紧张时用 `GLM_FP8_LOAD_ROWS=16 bash run-glm-ascendc.sh 0 0 --b-suite abc --timing graph`。
- 默认对每个混合小块调用一次带掩码的 FP8 向量函数。用 `GLM_FP8_MASKED=OFF bash run-glm-ascendc.sh 0 0 --b-suite abc --timing graph` 回到按连续热行段调用。跨次运行的构建切换只用于筛选，不能当作同轮配对。
- 来源为本仓库 `8e1534a` 的 NoPack 和 Split-KV 源码子集，保留其版权声明。当前独立库使用专用入口，禁止覆盖已有服务的 .so。设备侧改动见 `eaf165e`，连续段版本及测试见 `bfaa8c2`，掩码优化见 `e393fa6`。历史 Triton v3 的 4096 长度计时不适用于此处。

## 本地证据及边界

[CPU 回放记录](evidence/glm_ascend_cpu_replay.json) 共 36 组通过。使用近似 MXFP4、PyTorch CPU E4M3FN 和 FP32 在线 softmax。本轮 B 候选的 Ascend C 设备编译、精度和 A5 计时均待内网验证。以下为同一合成输入下 4 分片输出相对原始 BF16 数学参考的 L2。

| 逻辑 RoPE | 每行热命中数 | A | B | C |
|---|---|---:|---:|---:|
| 64 | 0 | 0.101195 | 0.101195 | 0.101195 |
| 64 | 43 / 33 / 30 / 34 | 0.103557 | 0.101922 | 0.101901 |
| 64 | 128 | 0.101921 | 0.096211 | 0.096373 |
| 0 | 0 | 0.100413 | 0.100413 | 0.100413 |
| 0 | 43 / 33 / 30 / 34 | 0.102722 | 0.101083 | 0.101080 |
| 0 | 128 | 0.101063 | 0.095315 | 0.095488 |

```bash
python3 kv-native-twopass/hotkv/glm_ascend_replay.py --seed 20261120
GLM_CPU_FULL=1 python3 -m pytest -q kv-native-twopass/tests
```
