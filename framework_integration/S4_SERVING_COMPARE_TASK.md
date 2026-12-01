# 31fe8cc之后：确认服务S4与纯C4的真实差距

当前trace已经出现`qsfa_recent128_batched_kv_split_attention`和`qsfa_kv_split_reduce_fp32_states`，证明此窗口选中新入口。报告两项均243次，平均90.86+18.85=109.71us；旧batched reader平均154.77us，记录值下降约29.1%。这是设备kernel时间摘要，不是完整reader wall时间，不是已验证的TPOT改善。

历史`fair_ab_20rounds.json`确实有同轮installed C4 80.99us、W128 S4 50.31us（paired ratio0.622）。但同样S4的W0为46.87us，热窗增加约7.3%；主要收益来自KV分片提高并行度。历史50.31已含attention+reduce，不得把本轮归约当成历史未计入来解释差距。

## 当前只整理现有证据，不重启服务

1. 等当前aiperf正常完成，提交实际ON结果。保留原OFF运行身份/条件；匹配不了则明确非同轮对照，不用23.5减3.5预报20ms。243次不能直接推导每步/每输出token开销，尚需target verify数与实际产出/接受token数。
2. 用已有真实worker RPC调用`collect_decode_state.collect_live_decode_state`，一次返回实际local H/head_groups、padding总T/B、plan选中S/AIC、cold pool与有效KV长度、库SHA。缓存计划或最后Python调用不是最近replay证据；与现有trace窗口对应不了须标UNKNOWN。不新建引擎，不为采集重启，不打印Tensor或调用tolist/cpu/synchronize。
3. 提取已有ON/OFF trace中的reader、reduce、native C4少量原始CSV行，保留表头/单位/设备rank/stream/Task及原有shape/grid字段。没有本轮OFF trace就明确缺项，不能用历史80us代替当前C4。两kernel均值之和也不包含Python打包/mask等完整reader耗时。
4. 返回此前独立batched数学/空prefix/Graph变输入控制的状态及小结果路径；缺项写未验证，不以服务能输出替代这些控制。大npz、SDK、激活和私有源码不上传。

## 查清几何后才做下一轮优化

历史Q4×S4=16AIC；服务T1×S4只有4AIC，T5–8走S2，T>8或小pool走fallback。必须看真实T，不能由并发/TP或kernel名字猜测。真实local H也不能用总heads/TP推断。

源码确认：服务版还增加qcum请求映射、bank/epoch/valid查询；热token每次分别读取position tag和epoch，`ReadServingScalar`各自有GM→UB搬运及事件等待。历史B1没有同等服务检查。**这些是额外工作，不是已测定的109.71/50.31差距归因**；当前报告中的cache-scatter解释同样尚无隔离证据。后续候选可考虑批量预取环标签，保留epoch/Graph原地更新和fault合同，不删检查。

禁止沿用报告的两条错误捷径：
- HotRing已保存127个历史KV，并不允许跨Query复用attention结果；Q/TopK变化后QK、softmax、加权输出仍需计算。
- Q=1不表示选集都在hot128；仍有选中冷token时不得跳冷端。只有实际选集全热才可跳，而现有full-hot tile已有免C4读/反量化路径。

本轮提交一个小JSON：实际运行几何/身份、现有trace摘录、aiperf实际结果和未验证项。无需重复跑50请求或重新编库来填已有证据；需新的公平性能实验时先使用已确认空闲的设备，不停现有服务。
