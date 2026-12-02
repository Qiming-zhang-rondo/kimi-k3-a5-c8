# 当前任务：一次短D侧decode profile，与已安排的P侧TTFT采集合并

用户已明确授权这次profiling。已有约16ms vs纯C4 14.55ms结果足以开始优化，不重跑50请求来证明回退，不要求先获得完全干净的对照。P侧TTFT已由用户安排；本文件补D侧TPOT，不重复要求P重采。

## 采集范围

- 保留当前已跑通FULL PD的权重、量化、Graph、APC、MTP、chunk和并发配置，保留四head归约、tag预取及两个host融合开关。内网agent不自动启停服务，不切换OFF，不改CANN/vendor。
- 用现场**已验证的**start/stop profiler方式，选稳定decode的一小段，覆盖可识别的完整target verify/draft轮次。优先一次约0.5–1秒；若原有schedule需要更长/跨少量请求才完成，沿用已验证方法并记录真实schedule，不猜接口或反复启停profile。
- 这段仅用于诊断，不将其中TPOT替换为之前无profiler的16ms，也不同时安排新的正式性能压测。能采CPU/runtime和NPU时间线就一起保留；已有profiler不支持的内容标UNKNOWN，不为诊断重启服务。
- 各rank分别保留，勿将8个rank、不同stream时间相加当wall。优先回传活跃decode rank及出现明显等待rank的有限摘录。

## 一次回传这些内容；缺项不阻塞分析

1. 当前run ID、D/P角色、rank/PID/device、源码和实际库SHA、profile时间范围；真实T/H/head_groups/S/AIC、Plan归约入口。使用已有worker RPC的`collect_live_decode_state`即可；没有现成RPC则从现有日志/trace保留能取得的字段，不能新建引擎冒充运行进程或重启新增接口。准备计划不是最近Graph replay证据。
2. 设备侧按**真实存在的完整名称**提取次数、原始时间单位、平均及总时长，能取得则保留stream/task/correlation、grid/block/shape：
   - qsfa_recent128_batched_kv_split_attention
   - **qsfa_kv_split_reduce_head4_fp32_states**，并检查是否仍有旧reduce或batched fallback
   - fused_serving_query_pack、fused_serving_routes
   - ViewCopy/InplaceCopy、Cast、Slice、where/zero、SearchSorted、H2D memcpy和同步
   - Prolog及MoE/HCCL热点供上下文参考
   不用旧18.78us替代当前Head4归约实测，不将全局Cast/Slice都算到reader头上。
3. 同一个decode窗口里，CPU提交、runtime同步和NPU活动的少量连续时间线，说明主要空隙/等待在哪。保留原字段/单位和关联ID；缺关联只能写观察，不能按每kernel假定10–20us倒算host差额。TaskID不等于eager；若有真实Graph replay/runtime记录一并提供，没有则UNKNOWN。
4. 上传/复用计数及native capture缓存是否禁用；host融合是否真正启用与实际新kernel名。目标是确认减少了操作，不在forward中添加tolist/cpu/synchronize或逐层日志。
5. 若已有metrics/计数日志，保留当前实际的MTP verify/draft/接受/输出token指标名称及窗口前后值。没有则UNKNOWN，不发明指标名，不将81次调用相加直接当每输出token的TPOT。
6. 纯C4只复用已有82.74us trace或已存在的同配置OFF trace，不为这轮诊断专门重启OFF。P侧摘要继续按用户已安排的路径返回；最终带共同运行身份和时间范围，避免把P prefill、PD、D decode混到一张总和表。

## 小文件提取

`collect_decode_profile_excerpt.py`只读本地CSV和可选metrics文本，不访问服务、不导Torch、不执行NPU。它保存实际表头、有限结构化原始行，时间字符串保留原单位，不会计算虚假的host占比或Graph结论。

helper可从主分支单独导出使用，**不要切换当前服务source_root指向的工作checkout**，也不改已加载overlay/库。输出父目录须已存在，JSON文件名须全新。

```bash
python framework_integration/collect_decode_profile_excerpt.py \
  --profile-dir /实际/D侧/profile目录 \
  --output /已有诊断目录/d_decode_excerpt_新名字.json
```

已有metrics快照时可追加`--metrics-before /实际/before.txt --metrics-after /实际/after.txt`。原始大trace、私有源码、请求文本、Tensor数据只留内网；提交这个小JSON及必要的有限CPU时间线摘录。路径、CSV列名、缺少include等常规问题由内网agent自主处理，不逐条找用户中转。

## 拿到这份profile后按实际热点调整

- 新归约仍占主要额外开销：针对真实T比较head tile 4→8或AIV分配，先确认实际可用核数；不强行跨核spin/barrier融合。固定16AIV下H8在T1可能只有8个有效任务，不能假设越大越快。
- 打包/路由或剩余copy占优：确认两个融合kernel及fallback布局，优先消除具体重复节点；H!=64/多head组仍可能有输出搬运。
- H2D/CPU等待占优：检查请求表复用实际状态和发生同步的调用点，再改对应代码。
- 若热点在MTP、通信或调度，按同窗口计数和时间线处理；不把差额预先归给reduce，也不凭算子时间和就认定75%是host。

本次只安排这一轮短采集；无新错误时保留服务，不另外索要多轮压测。
