# 当前暂停执行：本轮仅修改配置

用户要求服务由本人手动启动。内网 agent 本轮只执行 [CONFIG_ONLY_HANDOFF](CONFIG_ONLY_HANDOFF.md)，不要执行下方历史任务中的runtime更新、服务启动/重启、curl或测试步骤。待用户通知服务已拉起，再恢复PD闭环验证。

---

# 当前任务：验证 P 的 BF16 发布槽回收，连续两条真实 P→D 请求

新证据 e9111bb 是 `PD arena slot pool exhausted`，发生在 P `pin_finished_tails`。这是 runtime 生命周期/容量处理缺口。请求名里含 D 地址、`recent128_sends=13` 只证明请求来源/发送意图，不能证明已经 describe、READ、ACK。

## 本轮代码改动

1. 原来 BF16 的 native_done 只在主 worker 后续消费 get_finished 时更新，新 pin 发生在此前。现在给实际 sender 的 native task-tracker 完成方法加通知；原函数先执行并释放原生锁，再推进 BF16 回收。pin 前也非破坏性读取已经排队的 DONE，**不清除、不偷走原生 finished 事件**。
2. 回收仍同时要求 native 完成及所有已发出 descriptor 的精确 ACK。不会因 P 计算完、请求名、超时或只到一个 ACK 就覆盖旧槽。
3. 槽真实占用时，在释放新请求 ring bank 之前施加有界背压，等待时释放 bridge 锁，让旧请求的控制消息继续处理；不直接因暂时满槽抛出 pool-exhausted。
4. D 的 source-describe/NOT_READY 网络等待移出全局 bridge 锁，避免新请求等待 P 槽时，反过来阻止旧请求 import/ACK。
5. 新增 SOURCE_RELEASE 日志。仅传输边界记录，不在每层 forward 加日志、设备读回或同步。不增加 attention kernel，不改缓存布局或传输协议。

max_num_seqs 是同时计算数，不能等同“已计算完但还在等 D 领取”的数量。当前保留原有界 arena，不靠盲目扩槽掩盖回收问题。本轮不保证异常断连后的自动取消：若 30 秒后仍没有满足真实完成/ACK，会 fail closed 并报告各待传对象的 native_done/readers/acknowledged/awaiting_ack（请求 ID 已哈希），**不会伪造 ACK 或释放仍可能被读取的内存**。这个超时仍是 worker 异常，不能宣称任意传输故障已可恢复。

## 内网 agent 一次执行

1. 拉本分支最新代码，用实际已成功的 manifest/source-profile 流程更新 **P 与 D 两侧 runtime**，然后沿既有维护流程重启双方 worker。当前文件必须包含新增 pd_send_progress.py，不能只拷 pd_mooncake.py。无需换 CANN、vendor 包或重编 attention。
   ```bash
   python framework_integration/install_overlay.py \
     --mxllm-root "$ACTUAL_MXLLM_CHECKOUT" \
     --source-profile "$ACTUAL_SOURCE_PROFILE" \
     --apply --update-runtime --replace-edited-runtime \
     --output "$NEW_EXTERNAL_BACKUP"
   ```
   分别在双方使用其真实 checkout/profile/新备份目录。不沿旧 READ 文档“只重启 D”的历史步骤；READ 本地/远端参数修复继续保留。
2. 保留当前能启动的有效配置，记录 worker 实际 pool/chunk/budget 与 loaded commit。此轮可在目前 pool=1 下检验槽复用，但**不能把它算作并发8通过**；Q16384 单 chunk 也不能算 chunked prefill 已验收。不要为了绕过本次故障再扩大 pool/ring 或改量化/Graph/MTP/APC。
3. 用真实 P→D 入口连续跑两条不同前缀短请求，再跑一小批顺序请求（例如 5 条），不要直接上整轮 GPQA/性能压测。每条均须 D READ ret0 + BF16 tail imported，并且 P 的 SOURCE_RELEASE 发生后槽能复用。HTTP 有输出不能替代导入证据；native C4 load-failure 触发重算不计通过。
4. 如果临时槽满，可出现 BACKPRESSURE→CAPACITY_READY；必须继续完成并最终释放。若出现 BACKPRESSURE_TIMEOUT，原样回传 pending 小字典，不写“D没有ACK”的猜测：
   - native_done=false、acknowledged==readers：查原生 DONE 是否到达/回调是否装上；
   - native_done=true、awaiting_ack>0：查 D READ/import/exact ACK；
   - readers=0、native_done=false：还没有证明 D 领取过，核对实际传输意图与控制消息；
   - 不用超时强制回收或通过增槽掩盖。
5. 若专门测 P-only，使用没有远端 decode 传输意图的普通请求；它不应产生 recent128_sends，也不需要 SOURCE_RELEASE。带 do_remote_decode 意图却无人接收属于未完成的 PD 请求，不能直接跳过其生命周期。

## 只回传小报告

- 实际 commit、P/D PID、有效 pool/chunk/budget；第1/第2及后续短请求是否完成。
- 每条请求的 READ ret、tail imported、SOURCE_RELEASE 数量与相对顺序；BACKPRESSURE/READY/TIMEOUT 计数。用脱敏 hash 关联，不上传 prompt/原始请求 ID。
- 首个错误的公共 runtime 帧、pending 小字典、内网产物路径（有错误时）。
- 不上传私有源码、头文件、完整日志或二进制，也不重置设备/切包。

宿主回归已覆盖：真实 pin 在单槽下先回收已排队 DONE；原生 finished 事件保留；等待期间 ACK 可进来；未 ACK 超时不误释放；D 网络等待不持全局锁；普通 P-only 不发布尾部。A5 真实网络与连续请求仍需本轮验证。
