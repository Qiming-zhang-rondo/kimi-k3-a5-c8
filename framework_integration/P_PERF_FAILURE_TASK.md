# P 性能请求失败：一次收齐首错与真实 chunk，先不重跑压测

当前用户说明：短单curl成功，但性能测试将P打挂；max_num_batched_tokens=8192。仓库最新f301059只有PD地址顺序经验记录，没有这轮P压测首错。
这是独立于D端READ参数修正的排查项。D继续既有PD单curl任务，本任务不改变当前P/D代码、运行参数或服务进程。

内网 agent 直接从同一轮已有P压测产物提取以下小报告，不让用户搬私有源码/完整日志，不重启服务或清卡，不重新跑整轮压测：

## 1. 确认失败本身

- 真实P worker PID、时间、设备、测试用例/并发/实际输入与输出token数（字符数不替代token数）。
- 首个致命异常的类型、完整错误消息、栈中相关文件名/行号/函数名。消息/栈留内网，回传公共runtime相关帧与脱敏首错即可。
- 没有Python traceback时，取首个CANN/HCCL/driver错误及进程退出状态；只有后续EngineCore超时/HTTP断开不能作为根因。
- 区分Python guard、设备显存不足、host OOM kill、NPU执行故障或未知。不从“服务挂了”直接推断崩卡。

## 2. 同一运行的有效配置

只提取以下字段，不上传完整engine JSON或启动命令中的密钥：

```text
max_num_batched_tokens
max_num_seqs
enable_chunked_prefill
max_num_partial_prefills / max_long_partial_prefills / long_prefill_token_threshold（若存在）
sfa_recent128.window / execution / max_query_chunk
TP / PCP / DCP / DSACP
Graph实际模式与capture buckets
MTP draft token数
```

以实际失败worker的配置或对应原始启动产物为准；不能把D配置、后来修改的磁盘JSON或旧PID日志当成该P worker配置。

## 3. 已有失败步形状

日志已有时提取 metadata.max_query_len、全局num_input_tokens/num_actual_tokens、本rank query shape、DSACP pad/localrange。
没有记录就写NOT_RECORDED；不要加每层.tolist()/warning/同步再跑全量性能。

## 已核对的候选与约束

1. 默认recent128.max_query_chunk=1024；8192总批次预算并不保证单请求chunk≤1024。
   公共代码的serving_runner.bind_metadata和NativeProducer._bound会检查实际全局per-request max_query_len。
   若首错是“Set recent128.max_query_chunk ...”或相应bound，才可确认这个原因。
2. DSACP读用local query行，写环用global gathered token。不能将全局单请求chunk上限除以TP；也不能将8192除以客户端并发当作调度保证。
3. ring容量C=align128(128+Q-1)，Q1024→C1152，Q8192→C8320，增长7.22倍。
   每层总ring字节约max_num_seqs*C*1168。max_num_seqs不是客户端并发，不能未经显存核对直接改Q8192。
4. 另外检查首错是否为global/padded bucket超过max_tokens、DSACP范围不符、Graph未预热的lane/bucket/reader plan。
   短curl没有覆盖长chunk与大批次，不能单凭它排除这些问题。不能关闭Graph/MTP/并发/原CP设置来冒充通过。

若匹配明确首错，按对应公共代码定位并提出最小候选；先回传首错/有效配置/已知形状/本地产物路径四部分小报告。不要再发仅“建议降低并发”或“猜测OOM”的报告。
没有原始失败日志时明确报告缺失，保留当前成功产物，不继续盲跑A5。
