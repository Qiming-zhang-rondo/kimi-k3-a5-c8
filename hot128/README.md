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
