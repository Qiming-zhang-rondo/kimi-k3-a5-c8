# 062b976后续：保留现有服务，先测已交付split候选

最新提交是D侧trace摘要，不是新traceback。reader条目243次，平均154.77us、合计37.608ms；26.54%是报告给定的算子时间分母。这个热点值得优先处理，但不能把历史80us当本轮OFF reader时间，也不能从243=3×81倒算完整verify/输出token数。Graph replay本身同样有逐kernel TaskID。

## 一次提取现有证据，不重启不重跑50请求

1. 从现有ON/OFF trace提取CSV原样表头，再输出reader/nativeC4/Prolog的少量原始行：真实存在的完整名称、rank/device/PID、stream/task/correlation、start/duration及单位、task type、raw grid/block字段、原本已记录的shape/Graph/iteration/step。没有字段写UNKNOWN，不猜列名。OFF没有已保存trace则记录缺失，不用80us补。
2. 同窗口实际target verify数、draft调用数、输出/接受token数；没有就UNKNOWN。算子时间和可能重叠，不能当wall；每verify时间也不能直接当每输出token TPOT。
3. 从现有worker RPC使用新版`collect_decode_state.collect_live_decode_state`。本次工具补齐actual H/groups、预热T/B/pool/bucket、旧v4 derived AIC、最后Python入口shape、draft实际Graph flag、库身份；这些预热/最后Python记录不是最近replay证据。旧plan没有configuration()，工具不会调用它。不要新建引擎冒充当前worker。
4. 若已有Graph分支记录直接返回；没有时可从独立`sfa-batched-kvsplit-perf`分支stage `live_aclgraph_probe.py`，经已有RPC观察最多32次wrapper调用再collect-stop。它不需安装runtime或重启，不产生Tensor操作/设备同步，结果仅用于分支分类。现有RPC不可用则报告缺项，不开新公网管理接口、不重启启用日志。不要将探针期间的请求用于性能计时。

当前trace的实际kernel名是`qsfa_recent128_batched_serving`，没有提供split+reduce记录。因此该窗口实际跑的是原路径；可能尚未选择新候选，也可能总T触发新候选的大batch原路径。先查实际T与loaded库/配置，不能仅看branch文件说新kernel已用。

## 立即可执行的独立候选

代码已在分支`sfa-batched-kvsplit-perf`、commit `a6be921c0745067d5d36a1d169bb6d075406c594`，基于controller热修c53736b。另开本项目payload checkout，不切换/修改工作VA源码、已运行进程或vendor。按该分支`framework_integration/BATCHED_SPLIT_PERF_TASK.md`完成匹配工具链的独立构建、FP64数学/空prefix/Graph输入变化控制，然后10轮AB/BA完整reader对照。先不接服务、不重启模型、不跑全量GPQA。

按实际padding总T选：T<=4 S4、T<=8 S2、大T或小物理pool显式原路径。当前旧入口是AIC=min(16,T)、不分K；H按64分组，localH不能由TP8推断。新候选要用实际H/T，不能只跑最优B1/H64。

这次对照要包括query打包、mask和输出处理，不拿prepared独立50.48us当完整reader或服务成绩。若T>8本来就走原路径，必须如实标fallback，不能宣称此shape已用S4。数值/设备异常停止后续测量，保留小错误。

## 暂不采纳的捷径与下一优化点

HotRing已经保存历史BF16 KV。KV不变不代表QK、softmax或加权结果可跨Query复用；新的Query和QLI TopK都可能变。长上下文valid TopK2048时，不能因decode Q=1就忽略冷端。只有实际有效选集全部在热窗时，跳冷端才等价；已有全热tile路径也已跳过C4读/反量化。

真实可优化点之一是同一Query的标签读取：当前每个选中热token分别读取position/epoch，走tiny DMA+事件等待；若128行都选中约256次。后续可评估把这128对标签一次/环绕两段预取（约2KiB），但须验证UB预算、epoch/Graph更新、少热token成本。这不是跨token复用attention输出，当前没有其设备收益结论。

本轮只返回：实际几何/运行身份、原CSV小摘录、真实Graph分支或UNKNOWN、候选编译与数学控制、完整reader配对结果。保留TTFT/TPOT劣化报告，尚不能将8.9ms全部归因reader差值。服务操作仍由用户手动安排；若P/D仍报controller问题先按热修任务解决。
