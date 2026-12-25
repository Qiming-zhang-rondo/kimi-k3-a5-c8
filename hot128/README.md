# 评审与复现

这套源码针对 Ascend A5（dav-3510），参考环境为 CANN 9.2.1、PyTorch 2.10.0、torch_npu 2.10.0.post7、Python 3.12、VA 0.30。运行以下命令时从仓库根目录开始。未附镜像、权重、内部 VA 源码、二进制、服务配置及原始服务日志。

## 无卡检查

本地需要 Python 3.12、CPU 版 PyTorch、NumPy 和支持 ASan/UBSan 的 C++17 编译器。测试在临时目录生成 P 和 D 的独立代码副本，执行前缀边界、页地址、C++ 桥接语法、CPU 路由与历史写回、APC、MTP、PD、两端框架回归。仅复算设备配对数据可运行第二条命令。

```bash
bash hot128/test.sh
python3 -B hot128/results/summarize.py
```

[源码校验表](module-hashes.json)来自上卡所用的 P/D 部署目录。校验 P 的 47 份 Python 源码时，在内存中重建当时的预编译加载器，核对旧构建标识。新构建使用自己的扩展校验值。默认生成的 P 包允许 JIT。D 有 43 个模块，不引入 P 的固定历史代码。

## 查看完整生成内核

生成器在独立目录复用本仓库的 [C4 基础实现](../experimental/single_pass/) 和 [算子依赖](../native_c4_source/)。以下步骤无需 SDK 或 NPU。不要直接编辑生成文件。

```bash
set -euo pipefail
work=$(mktemp -d)
python3 -B hot128/ring128/build_src.py . "$work/src" .
cmp hot128/base-inputs.json "$work/src/inputs.json"
python3 -B hot128/ring128/p_fast/device.py "$work/src"
ls "$work/src/experimental/single_pass"
python3 -B hot128/stage.py P "$work/P-src"
python3 -B hot128/stage.py D "$work/D-src"
```

生成目录里的 `chunk_prefill_fast.asc` 是新 S1 入口，`chunk_batched_separate_query_serving_wrapper.asc` 为对照。两者共用 `chunk_commit.asc`。新入口使用 `arch35/p_*.h`。P 的源码由共同包叠加 [p_overlay](p_overlay/) 生成。D 只使用共同包。两个目录不能互相覆盖。生成过程不会安装 VA，也不会启动服务。

## A5 编译与单算子复测

在配好 CANN 和 torch_npu 的 AArch64 环境中设置 `ASCEND_HOME_PATH`。编译新 P 扩展无需模型或占用卡。上卡要有原 VA 配套的 `libqsfa_recent128_direct.so`。本轮使用的基础库 SHA256 为 `8f797f815b3ab6b248670dfe12c8ab59c97e432964a26ab6da56f741ed931a22`。这里只接收配套版本。不同构建须先复核 ABI、架构和调用契约。旧库的构建入口见 [CMakeLists.txt](../experimental/single_pass/CMakeLists.txt)。

```bash
set -euo pipefail
work=$(mktemp -d)
bash hot128/ring128/build.sh "$work/build"
python3 -B hot128/stage.py P "$work/P" --reader "${HOT128_BASE_READER:?}" --build "$work/build"
python3 -B hot128/stage.py D "$work/D" --reader "$HOT128_BASE_READER"
python3 -B hot128/ring128/p_fast/bench.py "$work/P" --inputs-only
```

有独占的测试卡时再执行下面两条。此时只需一张 A5，默认使用进程可见的 0 号卡。首轮可能 JIT 编译 C++ 桥，需安装 ninja。计时与 trace 分开。缺少任一内核或提交记录时，采集检查报错。

```bash
python3 -B hot128/ring128/test_paths.py "$work/P"
python3 -B hot128/ring128/p_fast/bench.py "$work/P" --out "$work/ab" --rounds 10 --warmup 3 --profile
```

需要提前编译桥时，在无设备容器内把构建好的 P 目录挂到 `/bundle`，设置 `PYTHONPATH=/bundle/framework_integration`，用 [bridges.py](ring128/p_fast/bridges.py) 的 `--build` 指定新目录。随后对新的 P 输出目录重跑 `stage.py P`，在原参数上增加 `--bridges <编译输出目录>`。把新包仍挂到 `/bundle` 并运行不带参数的 `bridges.py`，验证不触发 JIT。不要改变挂载路径或混用不同 SDK。

## 服务接入边界

沿用现有 VA 注册和 overlay 机制，将各自生成目录的 `framework_integration/sfa_recent128` 交给相应角色。只复制动态库不会更新 Python 选路。需要匹配 [安装器](../framework_integration/install_overlay.py) 的源文件和分支。上面的打包脚本只组装算子、桥与框架源码，不提供一键启动整模型的镜像。

- P 采用 TP8、DSACP、eager、32 请求槽、总预算 32000、每请求上限 1024。设置 `REQUEST_PD_ROLE=prefill`、`SFA_SHARED_P=1`、`SFA_HOT128_DIRECT_CHUNK=1`、`SFA_HOT128_PREFILL_FAST=1`、`SFA_RECENT128_DIRECT_QUERY=1`，并使 `SFA_SHARED_P_LIBDIR` 指向 P 包的 `reader/candidate`。新入口要求 `SFA_HOT128_PA=0`、`SFA_COMPACT_EXCHANGE=0`。主 KV 仍为分页 MXFP4。这里 PA 开关控制额外映射路径。
- D 保持 DP8、TP1、每实例 16 槽、64 token、FULL_DECODE_ONLY。不要在 D 设置 P 的专用开关。两端均使用 APC、16 个高精度快照槽、MTP3、主 KV 和 indexer MXFP4、`batched_kv_split4` 和 MooncakeConnectorV1。
- 静态 T 为当前卡补齐后的 Query 行数。冷池至少 2048 行时 T≤4 用 S4，5–8 用 S2，其余用 S1。更小冷池的分片数为 1。新 S1 要求 T>8、H64、TopK 2048 且通过 NoPack 布局检查。小 T 仍有分片归约。QLI 有效索引必须在前，余下连续填 -1。有效部分无需按 token 位置排序。
- 设备验收应在大 T 请求的每个 P rank 看到 `qsfa_recent128_chunk_prefill_nopack` 和 `hot128_commit_history`。旧 S1 为 `qsfa_recent128_chunk_nopack`。可用 [trace_check.py](ring128/p_fast/trace_check.py) 核对已有的双阶段 8 卡 trace。只看到安装成功、Python 日志或同名库无法证明设备实际命中。
- P 检查历史 128、工作环 0，D 检查 `RECENT128_PD_READ_END` 与导入计数，核对请求 ID、所有发送 rank 释放及故障位。APC 命中后核对恢复边界，MTP 分别验证接受 0–3 个草稿。另核查空流、重算、OOM 和整卡显存。回退应切回已验收的整套 P 目录，关闭 fast 开关只用于同包算子 A/B。

## D 端按预算缩容

两组测试均使用固定历史 128 行的 P。D 可单独启用缩容。它只改变启动前分配的环容量，保留原 D reader、图模式、QLI、主 KV、APC 快照和 Mooncake 传输格式。A5 1P1D 实测见[缩容对照](results/d256.md)。

**在 D 容器内**使用本分支 [mxllm_serve.py](../framework_integration/mxllm_serve.py) 时，将以下变量设在调用该脚本之前，预检和正式启动使用相同环境。若用 Docker，显式将变量传到容器内。P 侧保持原配置。

```bash
export REQUEST_PD_ROLE=decode
export SFA_HOT128_FIT_DECODE_RING=1
```

保留原有 `--query-limit 1024` 和显式配置中的 `max_query_chunk=1024`，并确认最终 vLLM 命令有且仅有一个 `--max-num-batched-tokens 64`。脚本将传给引擎的每请求上限收紧到两者较小值。若不使用本分支启动器，可在 D 启动脚本中直接把 `QUERY_LIMIT` 设为 64，同时生成一致的 `--query-limit 64` 和 `sfa_recent128.max_query_chunk=64`。调度预算和并发数不变。不能热改已分配的环。

D 在计算前写本轮 KV。MTP3 的 4 个 Query 需要前 127 行与当步 4 行，合计 131 行。按 128 对齐后至少 256 行。用 64 作为上限还可覆盖短段重算。APC 始终按 128 行保存，PD 仅交接已提交的有效尾部。P 在计算后提交历史，采用独立的直读路径。

| 验收点 | 预期 |
|---|---|
| D 计划日志 | `HOT128_DECODE_PLAN requested=1024 max_query_chunk=64 ring_rows=256 window=128` |
| D 分层诊断 | 8 个进程 × 79 层均有 `ring_capacity=256`、`request_pool_size=16`。核实实际分配，不能只看计划日志 |
| 服务 | 图回放、跨页及环回绕、短请求和长请求、APC 部分命中、MTP 接受 0–3 个草稿、尾部导入、有效流与显存峰值 |
| 回滚 | 使用原 1024 配置，取消开关，排空后重新启动 D。P 保持原样 |

以每卡 16 个请求槽、16 个快照槽、79 层、1168 字节每行为例，环和快照合计从 1802.19 MiB 降到 540.66 MiB，静态减少约 1261.5 MiB。引擎可能将释放空间重新分配给主 KV。整卡 HBM 采样峰值与静态分配量的变化并不相同。


在一次独立启动生成的 D 端诊断目录上运行下列检查。参数为实际生效的每请求上限，默认按 GLM‑5.3 的 8 个 D 进程、79 层和每卡 16 个槽核对。脚本只检查分配，图回放和传输仍需实际请求及设备追踪。

```bash
python3 -B hot128/check_decode.py "$D_DIAGNOSTICS" --bound 64
python3 -B hot128/check_decode.py "$ORIGINAL_D_DIAGNOSTICS" --bound 1024
```
