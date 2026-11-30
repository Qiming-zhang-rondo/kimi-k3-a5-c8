# 当前执行任务：旧 Mooncake wheel 的 D 端 pre-connect 注册

只更新 D，保留现有 P 服务。控制协议仍为 recent128_tail_v2，attention/C4布局/量化参数和原服务配置保持不变。

## 当前事实与修复

- C4主缓存可传输，BF16尾窗在D报 `Client memory verification failed`；框架重算兜底能返回输出，这不算真实BF16尾窗传输成功。
- 当前wheel没有 `disconnect_all_peers`。新候选不需要它；旧刷新方案不再是执行入口。
- P的 `Local buffer size is 0` / `Global segment size is 0` 是Store自身缓冲/segment配置，不会禁用独立arena注册，保持原配置。
- 匹配报错的HIXL实现对每项先验证server/source、再验证client/local。第0项client失败说明该项源范围检查通过，不代表全部P层已验收。

新代码在最外层Multi构造开始时解析实际子连接器配置并登记真实ServingState计划，不创建子对象或另一套引擎。
它包装实际 `global_te.get_transfer_engine`：原调用者以原参数、原环境创建/取得引擎，包装器在把该引擎返回给调用者之前注册arena。
因此Store-first和Mooncake-first两种顺序都先登记arena、后允许该调用者建client；原首个引擎调用者、QoS、timeout、环境、子连接器顺序和Store选路都保留。
实际Mooncake worker随后按state_key、state身份、引擎、device和冻结layer集合采用同一arena，不重复注册、不临时重连。

## 内网 agent 一次执行

1. 拉取 `sfa-framework-recent128`。在D原Python环境可先做只读依赖检查：

   ```bash
   python framework_integration/check_pd_client_capability.py \
     --output "$NEW_RUN/pd-client-capability.json"
   ```

   新版预期 `SUPPORTED_PRECONNECT_REGISTRATION`。`disconnect_all_peers:false` 是允许的；所需接口只有已有的register_memory、batch_transfer_sync_read、get_rpc_port。
   检查不创建引擎、不加载模型、不调用网络操作。不要再按旧任务要求安装刷新接口。

2. 沿原manifest流程备份并更新D runtime，沿用上次成功安装的source profile或expected哈希选项。实际路径与profile自行从原安装记录/manifest核对，不让用户转述，不猜新默认值：

   ```bash
   python framework_integration/install_overlay.py \
     --mxllm-root "$ACTUAL_D_MXLLM_CHECKOUT" \
     --source-profile "$ACTUAL_SOURCE_PROFILE" \
     --apply --update-runtime --replace-edited-runtime \
     --output "$NEW_EXTERNAL_BACKUP"
   ```

   保持原三处MXLLM source patch与manifest检查，不强制覆盖无法匹配的私有源码。P保持现有进程；不重编算子、不换CANN/Mooncake包。

3. 使用原启动命令启动新D worker，保留Graph/MTP/APC/并发/QLI和量化参数。启动日志应依次包含：

   - `RECENT128_PD_PRECONNECT_REGISTER ... before_getter_return=1 ... ret=0`
   - `RECENT128_PD_CLIENT_READY ... strategy=before_multi_children reconnect_calls=0`

   第一行必须发生在对应Store/native调用者建连接之前。记录 `engine_preexisting`：若为true，原生引擎在本轮外层Multi构造前已存在，不据此自动宣称它从未建过客户端。

4. 用原真实PD代理和原请求JSON运行一条短curl，再用不同前缀短请求验证连接/槽位复用：

   ```bash
   curl --fail-with-body -sS --connect-timeout 15 --max-time 180 \
     "$ACTUAL_PD_CHAT_COMPLETIONS_URL" \
     -H 'Content-Type: application/json' \
     --data-binary "@$ACTUAL_SMOKE_REQUEST_JSON"
   ```

   直接传输通过的必要日志：P `SOURCE_READY register_ret=0`；D `READ_END ret=0`；D `Recent128 BF16 PD tail imported`。
   实际worker计数successful_reads/completed_imports增加、failed_reads=0、client_registration_strategy=before_multi_children、client_refresh_count=0。
   不应出现KV-load-failure重算；有输出或服务没崩不算本轮通过。

5. 只推小型脱敏报告：commit、实际P/D PID/rank、capability、注册阶段、engine_preexisting、native/device一致性、两次READ/import/failure计数、首错标签与本地产物目录。
   指针、nonce、私有源、题目/激活及完整日志留内网。不要再让用户搬运多份文件。

## 如果仍失败

- `RECENT128_PD_CLIENT_PRECONNECT_REQUIRED`：外层构造计划没执行或worker没采用计划arena；不是让你放开guard。
- `CLIENT_ENGINE_MISMATCH / CLIENT_DEVICE_MISMATCH / CLIENT_CONTEXT_MISMATCH`：实际native接收引擎、arena、KV缓存或executor设备不一致。
- `SOURCE_BINDING_MISMATCH / SELECTED_PEER_RPC_MISMATCH`：源arena所属引擎与同一个native peer控制/读取端口不一致。不同TP peer端口可不同。
- 若PRECONNECT阶段、引擎/device及范围检查全通过仍报client未注册，记录engine_preexisting及该次原生首次连接/注册顺序。私有插件可能早于本轮Multi使用引擎；本候选不能凭宿主测试证明部署内不存在更早客户端，也不伪造刷新成功。

## 验证范围

237项框架宿主检查运行：236通过，1项本地source fixture跳过；另23项arena/传输检查通过。
新增集成测试使用真实Multi hook、计划/采用逻辑、对齐arena与ctypes字节地址，覆盖Store-first、Mooncake-first，以及“先连接后注册”的失败反例；模拟引擎没有disconnect接口。
这些不是A5/RDMA通过证明。先完成本轮实际P→D再测性能/GPQA，APC任意共享边界的高精度缓存仍是后续适配。

主实现依据：[HIXL注册与连接](https://github.com/hicann/hixl/blob/ce906d5d31399f90f4cd30513a9ec8d032df1c46/src/hixl/engine/hixl_engine.cc)、[既有client复用](https://github.com/hicann/hixl/blob/ce906d5d31399f90f4cd30513a9ec8d032df1c46/src/hixl/engine/client_manager.cc)、[本地/远端范围校验](https://github.com/hicann/hixl/blob/ce906d5d31399f90f4cd30513a9ec8d032df1c46/src/hixl/cs/hixl_mem_store.cc)。
