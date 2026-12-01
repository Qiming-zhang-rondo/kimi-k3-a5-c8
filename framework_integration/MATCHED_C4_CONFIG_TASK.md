# 当前优先：准备1024/32同条件纯C4基线，只改配置

用户已要求先把纯C4参数与recent128对齐。内网agent现在只准备和检查配置，完成后停下，把两条实际启动命令交给用户。服务由用户手动启动；不自动停止/重启任何服务，不安装昨晚新的APC候选，不改变CANN/vendor，不发压测请求。

## 输入与唯一特性差异

使用**当前跑出23.5ms报告的recent服务实际P/D配置**各自作为输入，不能从一个不同模型/旧配置拼凑。保存原件。纯C4基线明确 `additional_config.sfa_recent128.window=0`，保留完整该对象，避免遗留激活环境变量导致“没显式配置”误判。其余Graph、MTP(spec3)、QLI/indexer mxfp4、主KV mxfp4、量化参数、TP/DP、PD connector/角色/端口、Store/APC开关、显存利用率均与对应ON保持一致。

P侧对齐：`max_num_batched_tokens=1024`、`max_num_seqs=32`、ON的`max_query_chunk=1024`。前者是全局每步token预算，不是每条请求各1024，也不保证每个chunk恰好1024。D侧保留其对应ON的实际token预算和query容量，`max_num_seqs=32`；不要为了对齐P而把D预算改成1024。

工具从当前ON深复制出OFF，要求输入目标参数已经对齐；未对齐或top/scheduler_config重复字段冲突时拒绝，避免只改OFF却误称fairpair。遇到冲突由agent一次列出实际差异，准备同步后的新ON/OFF配置，不覆盖原件、不自动启动。不要静默关图/改MTP解决参数冲突。

```bash
python framework_integration/prepare_matched_c4_config.py \
  --input /实际/P-recent-working.json --output /新目录/P-c4-1024-32.json
python framework_integration/prepare_matched_c4_config.py \
  --input /实际/D-recent-working.json --output /新目录/D-c4-matched.json \
  --preserve-token-budget
```

必须核对实际启动链引用新文件。P和D都用新的OFF进程，不能只改D、让旧ON的P继续等待BF16 sidecar ACK；也不能运行中改window期待已安装的runtime/Store namespace自动撤销。不要用ON专用serving/prefix preflight拒绝window0的结果当作OFF错误。

工具不打印完整配置和秘密。输出短摘要：输入/输出文件SHA、对应的有效budget/seq/query值、变更路径、Graph/MTP/PD/QLI/APC/Store保留、service_actions=false。保留原始配置、本地差异、启动命令，不上传私有源码或完整环境变量。

## 并发口径

`max_num_seqs=32`是服务容量；ee90990的23.5ms是在**客户端并发1**测出的，不能拿新的纯C4并发32与它比较。

用户启动后，第一组沿用同一批50请求、实际ISL/OSL（报告为13513/720）、ignore_eos、客户端并发1，记录输入/输出token数、TTFT/TPOT/吞吐及缓存初始状态，获得server32/client1的直接对照。如测客户端并发32，则ON和OFF都需要同样一组client32；同一服务可切换压测并发，无需为此重启。

当前用户只授权本轮准备配置，先不要自动压测。后续测量沿用DECODE_PERF_REVIEW_TASK的Graph/MTP实际采证要求：FULL_DECODE_ONLY配置和已生成bucket不等于本次reader replay。OFF/ON Store namespace或历史cache命中不同，需要区分cold/warm；不能把命中差异全部归因reader。保留实际HBM/可用KV blocks，不能把相同util当作相同容量。
