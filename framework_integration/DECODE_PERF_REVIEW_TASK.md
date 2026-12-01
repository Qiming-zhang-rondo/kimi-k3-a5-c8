> 最新用户安排：先执行 [MATCHED_C4_CONFIG_TASK](MATCHED_C4_CONFIG_TASK.md) 准备1024/32纯C4配置，配置完成后停下。本文保留实际Graph/MTP采证要求，不授权自动重启或压测。

# ee90990 TPOT报告：先在现有服务采证，不重启、不改开关

用户最新要求审查性能。ee90990仅提交了一份汇总和分析请求，没有新traceback、实际部署commit、同轮C4基线、设备轨迹或Graph/MTP原始统计。本任务不替换START_HERE的APC候选，也不把5d90368描述为已经完成A5验收。不得自动启停服务、安装候选、改变Graph/MTP/APC/Store、重编vendor或升级CANN。

## 已核对的代码事实

1. 当前serving batched_v4是一条混合精度reader启动，内核里同时处理C4冷端和BF16热端；不是旧“两次attention+独立LSE merge”。存在head>64的多组调用，实际groups以worker为准。
2. serving_runtime.read预热后固定调用reader.read，缺lane/bucket时在capture阶段报错，未发现“捕获时静默转eager”的分支。reader的where/copy和桥接output.zero_均可形成额外设备工作；桥接用当前NPU stream启动ASC内核。源码结构不能证明本次服务确实replay了它，原生C4 Prepared-read的80us也不包含这些完整框架工作。
3. FULL_DECODE_ONLY表示允许匹配bucket的uniform decode使用FULL；prefill/mixed或未匹配bucket可能NONE，draft独立选路。现有captured bucket、配置字符串、Python read_calls都不能证明最近请求replay。PIECEWISE也不能当作attention已经入图。
4. 5d90368的Triton Capture/Restore是APC边界的BF16复制，刻意在Graph外；不会自动让attention入图。prefix_cache_slots=0时此分支不执行。正常稳态decode不应重复执行P→D BF16 RDMA。
5. bind_step每次metadata构建会重填bank/epoch CPU表并作两次默认阻塞H2D；这是step/lane级，不能乘78当成每层开销。可研究签名缓存，但本任务不盲改，先处理capture/replay与跨stream语义。
6. Native producer仅在真实DSACPContext+TP>1时额外逐层BF16 gather；普通TP>1不能据此认定额外HCCL。P/D实际producer_kind必须分别采集。

## A. 当前进程一次收集

复用项目现有的真实worker collective_rpc入口调用 `collect_decode_state.collect_live_decode_state(worker)`（文件在framework_integration/collect_decode_state.py）。不要新建LLM进程来冒充服务状态，不开新的公共管理接口。该callback只读取host元数据，不导入Torch、不读设备tensor、不同步、不改hook。

若现有服务没有可用的worker RPC，明确记录缺项，改用现有诊断文件/日志。不要为采集这个callback而重启或修改server。新的callback文件可能不在worker import路径；由内网agent用现有可序列化callback机制适配，不能改成启动另一套引擎。它会返回目标/draft实际wrapper类型、已有bucket、Graph配置、实际producer/CP配置、reader库SHA、ring容量和prefix计数。已有bucket仅证明生成过Graph。

另外，从当前运行容器只提取：服务PID/开始时间、实际import路径、安装manifest/payload、P/D去敏的有效配置（Graph/MTP、Q、max_num_batched_tokens、并发、QLI dtype、KV mode、APC/Store）。磁盘文件更新不代表旧进程加载了新代码，报告必须区分。

在同一小段稳态请求前后保存P和D的 `/metrics` 原文到内网，再提取实际存在的计数增量；不猜不存在的metric名。需要：

- 实际输入/输出tokens、TTFT、首/末token时间、请求成功数，分开cold和共享前缀请求；确认23.5ms是哪个原始指标。
- target verify次数、draft数/提出token数/接受token数，以及每verify实际输出tokens。若未暴露，写“未采到”，不能把720输出token当成720次decode。
- prefix Capture/Restore和PD交接计数：稳态增量不应与每token等比例；slots=0则不归因于prefix复制。
- 已有Graph运行统计/日志：如果原本启用cudagraph_metrics，提取CUDAGraphLogging的Runtime Mode/Count表；没有启用就不要重启打开。必要时使用当前环境已有的非侵入profile工具抓短稳态设备轨迹；先确认工具真实支持的方式，不猜命令/强行注入。
- 轨迹若可取，汇总reader、ring writer、HCCL、Graph launch、host空隙的调用数/设备时间及真实bucket；不要在forward加tolist/synchronize/每层warning。

缺少实际replay证据时，Graph结论必须保持UNKNOWN。没有C4同条件基线时，只能称“当前23.5ms”，不能称“比C4退化X%”。

## B. 后续真正A/B，待用户安排启动窗口

当前阶段不自动启动A/B。用户安排后，OFF/ON保持同构建、同模型/量化/QLI、同Graph/MTP/并发、同请求与采样、同P的实际chunk限制、同cache初始条件和容量口径；cold与paired-prefix hit分组。不能拿C4 chunk32000和recent chunk1024直接当reader收益/退化。

同时报告MTP接受率变化，这可能是精度路径造成的真实服务效果，不能全部塞给attention kernel。TTFT分开排队、P计算、PD、D首步；4.03/14=288ms只是倒算，不能作为每chunk实测。共享2048若实际命中，则待计算tokens也不同。

返回一份小JSON/CSV即可：运行身份、有效配置、当前请求/指标定义、已有bucket、实际Graph模式计数或UNKNOWN、MTP增量、P/D producer与CP配置、各设备阶段汇总、C4基线是否具备。保留原始报告，不上传私有源码、prompt、权重、大trace或全部环境变量。
