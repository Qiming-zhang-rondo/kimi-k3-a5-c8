# 当前入口已更新：P 发布槽回收修复

请先执行 [PD_SOURCE_LIFETIME_TASK](PD_SOURCE_LIFETIME_TASK.md)，本轮需要更新并重启 **P 与 D**，包含新增 pd_send_progress.py。下方保留的是历史 READ 参数修复说明，其中“只更新 D、P 保留进程”不适用于本轮。

---

# 当前任务：修正 Hot128 RDMA READ 的本地/远端参数顺序

仅更新 D runtime，保留 P 当前进程。无需更换包、改CANN或重编attention。

## 已确认的错误

Mooncake `batch_transfer_sync_read(session, buffers, peer_buffer_addresses, lengths)` 的第一组地址是本地D接收buffer，第二组是远端P源地址。
原生C4代码也是先传local KV地址、再传remote KV地址。旧Hot128路径反过来传参，后端会把P虚拟地址作为本地client地址检查、把D虚拟地址作为远端server地址检查。

因此此前SERVER/CLIENT错误变化并不能证明正确P源或D目标已通过全部校验；之前注册时序的归因未被实证钉死。
本次直接修正这个明确的接口错误，不再根据固定虚拟地址推断“另分配了临时buffer”。

当前实际目的buffer本来就来自arena.acquire，调用前有contains范围检查。跨进程/重启出现相同NPU虚拟地址不是另分配内存的证明。

修复后的两个入口共享具名参数helper：

```python
read_registered(
    engine, session,
    local_buffers=D_arena_addresses,
    remote_sources=P_descriptor_addresses,
    lengths=lengths,
)
# native: engine.batch_transfer_sync_read(session, local_buffers, remote_sources, lengths)
```

已改：
- `sfa_recent128/pd_mooncake.py`：真实服务读取。
- `sfa_recent128/pd_tail.py`：共享helper与通用接收器。

两文件必须一起更新。之前的字节复制测试fake也沿用了错误顺序；本次同步纠正，并增加本地/远端分开注册域的回归，旧顺序会在真实字节复制前被拒绝。

## 内网 agent 直接执行

1. 拉取本分支。P保持现有进程与v2控制协议；只沿原manifest流程备份更新D runtime，使用上次成功的source profile/expected哈希，不覆盖无法匹配的私有source：

   ```bash
   python framework_integration/install_overlay.py \
     --mxllm-root "$ACTUAL_D_MXLLM_CHECKOUT" \
     --source-profile "$ACTUAL_SOURCE_PROFILE" \
     --apply --update-runtime --replace-edited-runtime \
     --output "$NEW_EXTERNAL_BACKUP"
   ```

2. 原参数启动新D worker。保留既有arena/preconnect机制、Graph/MTP/APC/并发、QLI及量化设置。无需新增注册、刷新接口或调整Store buffer/segment size；本轮传输只修改地址参数顺序。
3. 用原请求JSON与真实P→D入口执行同一条短curl，再用不同前缀短请求验证复用：

   ```bash
   curl --fail-with-body -sS --connect-timeout 15 --max-time 180 \
     "$ACTUAL_PD_CHAT_COMPLETIONS_URL" \
     -H 'Content-Type: application/json' \
     --data-binary "@$ACTUAL_SMOKE_REQUEST_JSON"
   ```

4. 必须有D `RECENT128_PD_READ_END ... ret=0`、`Recent128 BF16 PD tail imported`、正常输出以及零sticky faults。
   successful_reads/completed_imports增加、failed_reads=0；没有KV-load-failure重算。只输出成功或fallback重算成功不算PD通过。
5. 若仍错，保留同一请求的PRECONNECT_REGISTER、READ_BEGIN(src0远端/dst0本地)、READ_END/后端首错。
   对照同PID/同引擎注册区间和两个地址角色，不再仅凭client/server词或地址重复猜测。只推脱敏结果/计数/首错/本地路径，不传私有源、指针/nonce或大日志。

## 接口证据与验证范围

[Mooncake READ绑定及转发](https://github.com/kvcache-ai/Mooncake/blob/486b6c6ea1b2956148ab8bc63cc88519bcbef7b6/mooncake-integration/transfer_engine/transfer_engine_py.cpp#L667)、
[Python参数名称](https://github.com/kvcache-ai/Mooncake/blob/486b6c6ea1b2956148ab8bc63cc88519bcbef7b6/mooncake-integration/transfer_engine/transfer_engine_py.cpp#L2107)、
[原生C4构造local/remote地址](https://github.com/vllm-project/vllm-ascend/blob/c09d3e20b9c45c80b34ae3781440d90904a44023/vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake_connector.py#L992)。

宿主测试不代替A5。先测真实直接传输，通过后再做TTFT/首段token间隔/稳定decode TPOT与GPQA；APC完整高精度前缀缓存仍为后续适配。
