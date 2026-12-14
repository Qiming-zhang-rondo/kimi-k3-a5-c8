# GLM Recent-128 · Ascend 950DT 单遍读取实验

## 本版能验证什么

在原始 TopK 上比较最近 128 个 token 的三种读取方式。三组共用输入、页表、历史 C4 字节和 softmax scale，FP8 热行直接从原始 BF16 KV 量化。每个查询按自己的绝对位置判断窗口。测量时固定输入，四个查询行全部有效。

| 组 | 历史 KV | 命中最近 128 个位置时 | 目的 |
|---|---|---|---|
| installed_W0 | MXFP4 | MXFP4 | 已安装的 cloud_ops_turbo 单遍基线 |
| A | MXFP4 | MXFP4 | 相同 NoPack 和 Split-KV 调度下的纯 C4 基线 |
| B | MXFP4 | BF16 | 热环精度对照 |
| C | MXFP4 | E4M3FN，每 128 维一个 FP32 scale | 目标方案 |

设备侧统一指定 C4 E2M1、E8M0、32 维分块、rint、`scale_alg=2`、`dst_type_max=7.0`。不支持该配方时直接报告错误。B1、KV8192、Q4、64 头、D512、TopK2048、Tile128。R0 保留原始 scale，物理 RoPE 槽补零到 64 维。该结果只能说明逻辑 NoPE 行为，不能估算去掉 RoPE 存储和计算后的速度。

## 在已获分配的内网 A5 上运行

复用含 CANN ASC、CMake、torch_npu、cann_ops_transformer 和 cloud_ops_turbo 的匹配容器。使用现有 ASCEND_HOME_PATH 和 ASC_DIR 或 CMAKE_PREFIX_PATH。脚本不安装软件，不重启服务。前两个参数依次为容器的逻辑卡号与 npu-smi 的物理卡号，示例假定二者均为 0。脚本在编译前和运行前检查空闲状态，不能代替现场资源分配。

```bash
bash run-glm-ascendc.sh 0 0 --timing graph --splits 4,2
```

默认覆盖 R64 和 R0，每种维度各测均匀随机 TopK、固定 128 个热命中和零热命中。可用以下命令单独验证原始采集，保留原始顺序、有效前缀、尾部填充和 scale。只接受本实验固定规格。去掉 `--timing graph` 仍做 Graph 精度验证，省略计时。

```bash
bash run-glm-ascendc.sh 0 0 --input /path/to/capture.npz --timing graph
```

脚本输出新的临时目录，保留 configure.log、build.log、run.log、results/results.json 和 results/summary.tsv。短测可加 `--rope-dim 64 --hits uniform --iterations 20 --repeats 4`。若未安装外部基线，显式加 `--skip-installed` 只比较 A/B/C。缺少外部基线时无法声称已追平已安装纯 C4 算子。

### 如何读结果

1. 先看每个 case 的 status。精度不通过时停止该次运行，失败 case 不发布性能数据。
2. L2_decoded 检查内核输出与实际缓存字节解码后 FP64 参考的一致性。整体和最差查询的相对 L2 都须不超过 1%。L2_BF16 衡量与原始 BF16 输入的 FP64 参考之差，含量化损失。
3. 对每组故意将 epoch 置为失效，逐查询核对命中告警。恢复后检查无告警。Graph 先回放四次，再破坏输出、部分和及当前写入槽，验证回放确实执行并恢复所有目标字节。回放与 eager 整体和逐查询误差门限为 0.1%。
4. read 包括读取、Attention 和必要的分片归并。pipeline 还包含当前四个 token 的量化、打包、写缓存及热环标签。两者均不含初始缓存构建、Q 投影、TopK 选择、服务调度。外部 W0 用预先合并的 Q，A/B/C 从两份 Q 直接读，均无计时区内的 Q 拼接。写入由 torch_npu 原生量化和张量操作组成，尚未融合成单一写算子。
5. 每对 AB/BA 交替计时。每轮用 NPU Event 测多次 Graph 回放的平均耗时，P50/P95 为各轮均值的分位数。median_ratio 是同轮候选耗时除以基线耗时的中位数。记录输入与动态库 SHA256、命中数和热区 softmax 质量，按实验条件分别比较。

## 实现与回退

- [设备代码](experimental/single_pass/arch35/kv_quant_sparse_flash_attention_service_vector_mla.h) 在命中行跳过 C4 搬运，读 512 个 FP8 值、4 个 FP32 scale 和 16 字节填充。RoPE 单独保留 BF16。热行解码直接写入片上 NZ 布局。四个窗口覆盖 131 个位置，热环容量取 256。按 TopK 列拆成 2 或 4 个分片，用共享的在线 softmax 和 FP32 状态归并。
- [构建配置](experimental/single_pass/CMakeLists.txt) 默认按 32 行加载，FP8 显式 UB 申请估算 258304 字节，实际余量需以编译器为准。资源紧张时用 `GLM_FP8_LOAD_ROWS=16 bash run-glm-ascendc.sh 0 0 --timing graph`。
- 默认对每个混合小块调用一次带掩码的 FP8 向量函数。用 `GLM_FP8_MASKED=OFF bash run-glm-ascendc.sh 0 0 --timing graph` 回到按连续热行段调用。跨次运行的构建切换只用于筛选，不能当作同轮配对。
- 来源为本仓库 `8e1534a` 的 NoPack 和 Split-KV 源码子集，保留其版权声明。当前独立库使用专用入口，禁止覆盖已有服务的 .so。设备侧改动见 `eaf165e`，连续段版本及测试见 `bfaa8c2`，掩码优化见 `e393fa6`。历史 Triton v3 的 4096 长度计时不适用于此处。

## 本地证据及边界

[CPU 回放记录](evidence/glm_ascend_cpu_replay.json) 共 36 组通过。使用近似 MXFP4、PyTorch CPU E4M3FN 和 FP32 在线 softmax。原生 CANN 的 alg2_max7 精度、Ascend C 设备编译和 A5 计时均待内网验证。以下为同一合成输入下 4 分片输出相对原始 BF16 数学参考的 L2。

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
