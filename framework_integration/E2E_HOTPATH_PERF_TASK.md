# 端到端未达标：独立热路径候选

基于主分支2cc17237，候选分支`sfa-e2e-perf-2cc1723`。不替换主分支已运行代码，不自动启停服务，不升级CANN/vendor，不关闭APC/PD/MTP/Graph/chunked prefill。当前ON-S4 ITL22.3ms vs OFF14.55ms（+53.3%），吞吐36.6 vs54.05tok/s（-32.3%），**未达性能验收**。不能用单算子收益宣布成功，也不能凭profiler混跑就假定去掉它会达标。

## 原因与证据边界

历史B1/Q4/H64的S4单算子50.31us，包含attention+reduce，不包含服务层打包/路由/APC。Q4×S4=16AIC。当前服务split+reduce摘要109.71us，实际T/H/S/AIC没有采集；若T1/S4只启4AIC，但本次不能将这个假设当定论。当前也没有同期OFF reader trace，不能把旧80.99us当成本轮C4耗时。

当前S4比旧服务V4的kernel摘要快约29%，并不代表比当前纯C4快；也不能把kernel时间和外推为TPOT。旧V4为APC OFF/slots0，当前S4为APC ON/slots16，ON/V4也不是单变量对照。aiperf中途开了profiler，干扰量未知；stream overlap、MTP接受变化及CPU提交代价未量化，不接受猜测归因。

## 已写的候选代码

1. Prefix无Capture/Restore/Drop且无待完成事件时，不逐步扫描每层/READY槽。真实复制、恢复、drop仍保留事件与层合同检查；APC功能不关闭。
2. 同lane同stream、完整bank/epoch请求映射相同且确认未capture时，复用上次上传，省两次重复H2D；请求/顺序/epoch/padding改变即重传。已见capture或状态不明永久保留原复制，不省Graph内所需更新。因此不能承诺所有Graph场景都命中缓存。
3. 仅新reader真实S>1路径：连续TopK直接传入，H64单组直接返回归约输出，省两处重复where。依据是无效task写零partial、归约覆写全部最终行。非连续输入、H!=64布局处理、旧reader及S1fallback仍保留原处理。Q/RoPE两次打包尚未融合。
4. 可选`QSFA_BATCHED_PREFETCH_TAGS=ON`（默认OFF）：每query/task首次选中热token时，将最近128范围的position/epoch批量搬入独立2112B UB，后续校验读UB；只在单次kernel/query内缓存，每次Graph replay重新读取。保留完整epoch/tag/fault和C4安全回退，不跨token复用attention。

## 下一机器窗口的一次执行顺序

复用工作成功的S4库作为只读基线。仅先验证Python候选的前三项；新prefetch库在独立目录构建，三个QSFA_BUILD能力ON、dav-3510不变，加`-DQSFA_BATCHED_PREFETCH_TAGS=ON`。检查ABI2/160/112及`QsfaBatchedKvSplitTagPrefetchEnabled()==1`；OFF控制应为0，旧库可能没有新marker，不可据缺marker冒称候选开启。此设备候选尚未经A5编译/UB/数学/Graph验证。

两种设备版本都先独立用现有`run_batched_smoke.py --kernel batched_kv_split4 --graph --poison-invalid-topk`跑默认多请求矩阵，再补`--topk-prefix 0`和257。此新参数将无效行TopK故意改为合法正数，验证valid guard/reducer确实写零，而不是输入mask碰巧清空；初始和原地Graph变输入阶段都执行。坏epoch、环回绕、不同bank以及输入变化门禁保持。任一设备/数值错误停止测性能，不放宽阈值。正常工具链错误由内网agent自主修复，不逐条让用户中转。

门禁全过后，按实际worker T/H/padding、TopK、pool和Graph路径做完整reader对照，包含打包/掩码；不得只展示prepared kernel。确认空闲设备才测单算子，不在有D业务的卡上测后归咎环境。

服务端性能由用户安排启动，以下参数全部与OFF匹配：源码/权重/量化参数、util、chunk、并发、MTP/接受策略、APC/Store、P/D配置和压测输入。测量期间不开profiler、不采样同步诊断；trace另开诊断窗口。不要重复部署只为补路径字符串。

同一个结果包一次返回：冷/热APC请求状态，干净压测TTFT/ITL/吞吐，现成metrics的target verify/draft/accepted/output token差值，真实T/H/S/AIC与库SHA，独立Graph/empty/epoch结果。无已有metrics则标缺项，不伪造公式。ON和OFF的prefix warm状态分别说明，不将不同APC状态称单变量对照。

验收以实际端到端结果为准；本候选没有任何已测A5加速或消除53%回退的保证。若仍回退，提交完整reader与CPU/设备时间线的有限摘录，定位剩余关键路径；不以单算子胜出替代服务验收，不删除所需功能取巧。
