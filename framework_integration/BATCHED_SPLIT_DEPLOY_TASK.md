# 当前交付：把已测B1 S4补成真正的batched服务入口

用户已确认此次应只替换reader，不重做APC、chunked prefill或PD。主分支现在包含可选`batched_kv_split4`代码；保留原`batched_v4`默认值，不自动切换运行服务。旧B1的`kv_split4`不能直接当batched服务入口，禁止只改旧名字硬接。

当前接线代码已写好，尚待A5编译/数学/Graph验收和真实服务部署。历史50.48us是独立prepared-read，不是新入口的已测成绩，更不能预报TPOT15–19ms。

## 保持原服务合同

沿用原MXFP4 packed400 C4缓存、BF16 recent128、TopK2048、bank/epoch和生命周期。APC配对缓存、chunk续算、PD传输不重新设计；controller热修c53736b保留。小batch按padding总T选择S4(T<=4)或S2(T<=8)；大prefill/T>8保留原batched入口，明确报告fallback。原生量化、QLI、权重、Graph/MTP、APC/Store开关、并发与调度预算不顺带改变。

本次主分支只合入可选reader/独立测试/诊断工具，**没有合入独立性能分支中的prefix空操作加速和bank/epoch上传缓存**。先验证换reader这一个变量，避免再混淆归因。

## 1. 独立构建，先别加载模型

### 2cd2cfb 后续：链接路径与库保护

报告已确认新库编译成功、四项导出存在并同步两节点；这不等于已通过设备测试。本次CMake改为从选定`SFA_SDK_ROOT`/`SFA_ASC_ROOT`查找`ascendc_runtime`，用绝对路径链接；找不到则在configure阶段直接报错。无需靠全局`LIBRARY_PATH`碰巧选库，也不要混用9.1/9.2等安装。

标准流程固定为：读取工作build的`CMakeCache.txt`获得真实SDK、ASC编译器、ASC包搜索路径/工具链；在**全新build目录**沿用这些参数，明确打开下面三项能力及dav-3510架构；构建、检查导出/ABI、独立NPU数学/Graph验证；通过后生成指向新目录的P/D候选JSON，由用户启动。若使用容器`docker exec`，在该shell中显式沿用这套匹配SDK环境，不能假设交互shell的bashrc已执行。新库启动和加载仍需要原来已验证的CANN运行环境。

CMake/Make不保证原地重链失败后保留旧.so。**不要原地重建工作目录，也不要仅依赖备份后覆盖**；新build目录失败不影响工作库，配置路径切换才是发布动作。已经覆盖的库先保留其SHA/构建记录，不在活worker中反复替换文件或假设同路径重编就会热更新。两端当前工作库若已是新库，仍先执行下面独立门禁，未通过不启服务性能测试。

### 73b09aa 构建报错的直接处理

`undefined symbol: QsfaBatchedKvSplitAbiVersion` 表示实际加载的库尚未编入新batched入口，不是Attention数值错误。`QsfaSinglePassKvSplit*`是旧B1接口，不能代替`QsfaBatchedKvSplit*`。新增选项仍默认OFF，以保留原工作构建；候选显式开ON，不必升级CANN或修改APC/Graph/MTP配置。

内网agent沿用已验证的SDK、ASC编译器和其余编译参数，自主在**新build目录**构建。不要覆盖正在工作的`/tmp/hot128_serving/reader-build`或已加载的.so。明确追加下列参数，避免CMake旧cache中有依赖项OFF：

```text
-DQSFA_BUILD_BATCHED_KV_SPLIT=ON
-DQSFA_BUILD_KV_SPLIT=ON
-DQSFA_BUILD_BATCHED_SERVING=ON
-DCMAKE_ASC_ARCHITECTURES=dav-3510
```

配置日志必须显示三项能力ON；然后`cmake --build 新build目录 --target qsfa_recent128_direct -j16`。编后先用`nm -D --defined-only 新build目录/libqsfa_recent128_direct.so`检查四个`QsfaBatchedKvSplit*`导出及原`QsfaBatchedServing*`fallback导出，再执行下面的独立数学/Graph门禁。可直接复用`serving_preflight._probe_library(新库路径, "batched_kv_split4")`查询ABI（只查询host能力，不调用Launch）。两节点部署文件必须SHA一致，且各自SDK匹配。

**不要编完立即重启服务**。独立门禁通过后再准备候选配置，最后由用户手动启动；禁止agent自动重启P/D。如果三项ON且构建成功后仍缺符号，检查正在读取的.so绝对路径、SHA和链接日志，不重复切换Python配置掩盖库错位。返回编译退出码、能力检查、独立用例结果和库SHA即可，不上传大dump。

保留工作库，在新目录沿用已验证的SDK与ASC编译器；不改CANN/vendor、不升级、不覆盖现有.so。CMake配置`CMAKE_ASC_ARCHITECTURES=dav-3510`，显式启用：

```text
QSFA_BUILD_BATCHED_SERVING=ON
QSFA_BUILD_KV_SPLIT=ON
QSFA_BUILD_BATCHED_KV_SPLIT=ON
```

新能力检查须为`QsfaBatchedKvSplitAbiVersion=2`、`BuffersBytes=160`、`TilingBytes=112`，且有`QsfaBatchedKvSplitLaunch`；原ABI1仍提供大T路径。Python选new reader而库缺新符号必须在加载权重前失败，不自动改回old reader冒称成功。

从已有worker/trace提取实际local heads和padding后的T/B。TP或并发不能代替shape。以下`--heads 64`是示例，改成实际值，所有输出新目录：

```bash
python experimental/single_pass/run_batched_smoke.py \
  --library-dir /实际/新build --source-root /实际/本项目源码 \
  --kernel batched_kv_split4 --heads 64 --keys 8192 --graph --benchmark \
  --output /新目录/split-main-matrix
python experimental/single_pass/run_batched_smoke.py \
  --library-dir /实际/新build --source-root /实际/本项目源码 \
  --kernel batched_kv_split4 --heads 64 --keys 8192 --graph --topk-prefix 257 \
  --case b2_q2 --case b2_q4 --output /新目录/split-prefix257
python experimental/single_pass/run_batched_smoke.py \
  --library-dir /实际/新build --source-root /实际/本项目源码 \
  --kernel batched_kv_split4 --heads 64 --keys 8192 --graph --topk-prefix 0 \
  --case b2_q2 --case b2_q4 --output /新目录/split-empty
```

必须通过多请求映射、FP64独立数学、空partial、qcum/valid/分页/epoch原地变化后的Graph回放、坏epoch sticky fault。10轮AB/BA测完整reader（含打包/掩码/输出），不是单个prepared kernel或服务TPOT。任何编译/控制/设备错误先停并保留原始小错误，不先跑服务和GPQA。内网agent在独立用例中自主修正常工具链/API问题，不逐条找用户中转。

## 2. 通过后只准备新的服务配置

P/D分别从实际已跑通ON JSON复制，不从旧纯C4脚本拼。使用新增`prepare_batched_split_config.py`，显式给新source_root/library_dir/diagnostics_path；输出独立JSON，保留所有原功能参数，仅替换reader选择和独立产物路径。输入必须为serving/window128/single_pass/preserve，不能把旧accuracy_eager或B1接口当服务。

仍由用户手动启动P/D，内网agent不自动启停。启动前先跑host能力预检与installer的来源/备份检查。不要使用只含配置文件、却没有更新Python和新.so的假候选。

## 3. 必须交付“实际用上”的证据

1. 运行进程实际import路径、runtime manifest、实际库SHA和ABI2能力。
2. 真实准备计划的`selected_path`、`kernel_entry`、`split_count`、`aic_count`与T/B/H。新bridge提供Plan.configuration；旧bridge没有此API，不调用它。新版collect_decode_state只读已缓存的计划摘要，不操作NPU。
3. 首个小请求的实际trace：小T应出现`qsfa_recent128_batched_kv_split_attention`及`qsfa_kv_split_reduce_fp32_states`。只看到旧`qsfa_recent128_batched_serving`时，必须说明是未选new、库/代码错位还是T/K触发明确fallback，不能写“接入成功”。预热计划/Python调用记录不是最近Graph replay证据。
4. 同一次启动复用原功能回归：冷请求、APC重复/共享前缀命中恢复、至少两chunk续算、PD、Graph/MTP、并发。目的验证reader替换没破坏已实现合同，不重做这些机制。尚未触发的分支标未触发，不伪报通过。
5. 最后按matched条件测原基线与新reader的TTFT/ITL/吞吐/MTP接受率，再做GPQA。每verify耗时不能不经输出token数就减到TPOT上；不能用历史80us假造本轮OFF reader。

图是否实际replay仍可用`live_aclgraph_probe.py`的有界RPC探针，取最多32次分支后卸载；只分类，不用于性能计时。已运行服务没有现成RPC时报告缺项，不为诊断重启或开新公共管理接口。整个本任务不以换精度/删TopK冷端来提速。
