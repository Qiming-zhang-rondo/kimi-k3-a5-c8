# 浠诲姟锛氬垽瀹?P 渚у弽澶?OOM + 寮曟搸鍋囨椿鐨勬牴鍥狅紝骞剁粰鍑烘渶灏忎慨澶?
## 0. 涓€鍙ヨ瘽鐜扮姸

P锛圱P8 + DSACP + recent128锛夊湪 1P1D 鍘嬫祴涓?*涓€灏忔椂鍐呬袱娆?*鍑虹幇 NPU OOM锛岄殢鍚庡紩鎿庤繘鍏?鍋囨椿"鐘舵€侊細31 涓姹傛案杩滃仠鍦?`vllm:num_requests_running`锛宍/health` 浠嶇劧杩斿洖 200锛屽鎴风璇锋眰鏃笉瀹屾垚涔熶笉鎶ラ敊銆傛暣涓?1P1D 閾捐矾鍥犳鏃犳硶娴嬪嚭浠讳綍鏈夋晥鏁板瓧銆?
闇€瑕佷綘**鍒ゅ畾鏍瑰洜骞剁粰鍑烘渶灏忎慨澶?*锛屼笉鏄粰寤鸿娓呭崟銆?
## 1. 鐜板満璇佹嵁锛堝凡鎻愪氦锛屽彲鐩存帴璇伙級

| Commit | 鍐呭 |
| --- | --- |
| `09d2404` | `evidence/p_chain_1601.json` 绗竴娆?OOM 鐨勫畬鏁村洜鏋滈摼锛?6:01鈫?6:31锛?|
| `f644755` | `evidence/p_recurrence_1706.json` 绗簩娆″鍙戠殑閲忓寲璇佹嵁锛?7:06鈫?7:20锛?|
| `ae752f8` | 闀?prompt 瑙﹀彂 `max_query_len > max_query_chunk` 鐨勫垎鏋?|
| `19a4429` | 浣犵粰鐨?chunked prefill 鎭㈠鏂规锛堝凡搴旂敤锛?|

鍏抽敭鏁板瓧锛堜袱娆′簨浠朵竴鑷达級锛?
```
OOM 浣嶇疆: vllm_ascend/attention/context_parallel/sfa_cp.py:883 _finalize_o_proj
          tp_group.all_gather(local_output.contiguous(), dim=0)
          鈫?base_device_communicator.all_gather 鈫?torch.empty(372.00 MiB)

褰撴椂鏄惧瓨: NPU 0 / 91.75 GiB 鎬诲閲?          85.42 GiB 宸插垎閰?/ 379.68 MiB 绌洪棽 / 85.83 GiB reserved
璋冨害鐘舵€? kv_cache_usage=0.8806, num_running_reqs=31
閰嶇疆:     gpu_memory_utilization=0.95, max_num_batched_tokens=32000,
          max_num_seqs=32, long-prefill-token-threshold=1024,
          prefix_cache_slots=16, window=128, enable_prefix_caching=True,
          MTP num_spec_tokens=1, enforce_eager=True, kv_cache_dtype=fp8
```

绗簩娆★紙17:0x锛夐澶栬娴嬶細

```
P: NPU OOM 脳3, PrefixWorkerError 脳4, mooncake put 澶辫触 0 娆★紙涓婃 14 娆★級
   vllm:num_requests_running = 31.0锛屾案涓嶅洖钀斤紱chat POST 鍙湁 4 鏉¤繑鍥?200
proxy: 5001 瓒呮椂 54 娆? 5003 prefill 涓嶅彲鐢?11 娆? 8499 鐢ㄦ埛鏀惧純 65 娆?D:     32 鏉¤姹傚彧鏀跺埌 3 鏉★紱recent128 鐑熬浜ゆ崲澶辫触 4 娆?aiperf: 32 骞跺彂鍙畬鎴?1 鏉?鈫?Benchmark stalled 600s 鈫?abort
```

## 2. 闇€瑕佷綘鍒ゅ畾鐨勪笁涓€欓€夋牴鍥?
鎸変綘鐨勫垽鏂帓搴忥紝骞跺姣忎釜缁欏嚭**鍙墽琛岀殑楠岃瘉鏂规硶**锛堟垜浠彲浠ュ湪鐜板満鍋氾級銆?
### 鍊欓€?A锛欴SACP `all_gather` 鐨勪复鏃惰緭鍑哄紶閲忎笉鍦ㄦ樉瀛橀绠楀唴

- 鐜拌薄锛歚torch.empty(372 MiB)` 鍦?`kv_cache_usage=0.88`銆佷粎鍓?379 MiB 鏃跺け璐?- 寰呭垽锛氳繖涓?out-of-place gather 鐨勮緭鍑烘槸鍚︽湰搴旀潵鑷?*棰勫垎閰?workspace**锛熻嫢鏄紝璇风粰鍑?  1. workspace 鐨勫昂瀵稿叕寮忥紙琛屾暟鎴栧瓧鑺傦紝渚濊禆 `max_num_batched_tokens`銆乭idden銆乀P 鍒嗙墖锛?  2. 搴斿湪浣曞鍒嗛厤锛坄_finalize_o_proj` 鍓嶄竴娆℃€?vs 姣忓眰澶嶇敤锛?  3. 鑻?vllm-ascend 宸叉湁鍚岀被 workspace helper锛屾寚鍚嶅畠
- 鑻ヤ笉鏀逛唬鐮侊紝浠呰皟 `gpu_memory_utilization` 鍒板灏戞墠**淇濊瘉**瀹夊叏锛熺粰涓€涓暟锛屼笉瑕佽寖鍥?
### 鍊欓€?B锛氭偓绌?prefix capture 琚笅涓€姝ョ洿鎺ュ垽姝?
- 鐜拌薄锛歚prefix_worker.py:273 begin_step` 鎶?  `PrefixWorkerError: Previous prefix captures lack the post-producer callback`
- 寰呭垽锛氬綋涓€姝ュ湪 Capture 涔嬪悗銆乸ost-producer callback 涔嬪墠琚墦鏂紙OOM / KV put 澶辫触锛夛紝
  **璋佽礋璐ｆ竻鐞嗘偓绌?capture**锛熺幇鍦ㄧ殑瀹炵幇閫夋嫨"涓嬩竴姝ユ姤閿?锛岃繖浼氳繛甯︽暣寮曟搸銆?  鏄惁搴旇锛氫涪寮冭 entry 骞剁户缁?/ 璧?fault-tolerance 璁╁湪閫旇姹備互 5xx 缁撴潫锛?  璇锋槑纭繖鏄璁℃剰鍥捐繕鏄己闄枫€?
### 鍊欓€?C锛氬紩鎿庡亣娲荤己涔忔敹灏捐矾寰?
- 鐜拌薄锛歄OM 鍚?31 涓姹傛案涔呭仠鍦?running锛宍/health` 浠?200锛宲roxy 缁х画鎶曢€?- 寰呭垽锛歷LLM 鐨?fault-tolerance锛坄engine_core_sentinel.py`锛夊湪杩欑 worker 渚у紓甯镐笅
  鏄惁浼?abort 鍦ㄩ€旇姹傦紵涓轰粈涔堟病瑙﹀彂锛熼渶瑕佷粈涔堟潯浠舵墠鑳芥妸璇锋眰浠ラ敊璇舰寮忚繑鍥烇紵
- 杩欐潯瀵规垜浠渶鑷村懡锛?*瀹冭"鍋ュ悍"涓?鍙湇鍔?鑴遍挬**锛屼换浣曞帇娴嬬粨鏋滈兘涓嶅彲淇?
## 3. 鎴戜滑宸茬粡鍋?娌″仛鐨勪簨锛堥伩鍏嶉噸澶嶅缓璁級

宸插仛锛?
- `max_query_chunk` 鎭㈠ 1024 + `--long-prefill-token-threshold 1024`锛堜綘鐨?19a4429锛?- P 鍚姩鑴氭湰缁琚┖琛屾墦鏂鑷?TP=1 鐨勯棶棰樺凡淇紙`cedbeaa`锛?- D 渚?`serving_native` 璺嚎宸茶窇閫氾紝`health=200` 绋冲畾锛屼笌鏈 P 鏁呴殰鏃犲叧
- GPQA 鏁版嵁闆嗗凡鏈湴鍖栵紙`gpqa_diamond.csv` 198 棰橈級锛宍ais_bench 3.1.0` / `aiperf 0.15.0` 鍙敤

鏈仛锛堢瓑浣犵殑鍒ゅ畾鍐嶅姩锛屼互鍏嶇櫧璺戞満鏃讹級锛?
- `gpu_memory_utilization` 浠嶆槸 0.95锛?*0.88 灏氭湭楠岃瘉**
- `prefix_cache_slots` 浠嶆槸 16锛屾湭缂╁噺
- 鏈皾璇曠函 C4 baseline锛坵indow=0锛変綔涓哄鐓?
## 4. 鏈熸湜浜у嚭锛堣鎸夋鏍煎紡鍥炲锛?
1. **鏍瑰洜鍒ゅ畾**锛欰 / B / C 涓摢涓槸棣栧洜锛屽叾浣欐槸鍚庢灉杩樻槸鐙珛缂洪櫡
2. **鏈€灏忎慨澶?*锛氭敼鍝釜鏂囦欢鍝竴琛岋紝鎴栨敼鍝釜閰嶇疆椤瑰埌鍝釜鍊硷紙鍙洿鎺ユ墽琛岋級
3. **瀹夊叏 util 鏁板€?*锛氳嫢淇鍓嶅繀椤诲厛璺戣捣鏉ワ紝缁欎竴涓繚璇佷笉 OOM 鐨?`gpu_memory_utilization`
4. **楠岃瘉娓呭崟**锛氳窇瀹屼竴娆″帇娴嬪悗锛屾垜浠妫€鏌ュ摢鍑犱釜鎸囨爣/鏃ュ織琛屾潵纭鐪熺殑淇ソ浜?   锛堜緥濡?`num_requests_running` 蹇呴』鍥?0銆乣PrefixWorkerError` 璁℃暟蹇呴』涓?0 绛夛級

## 5. 鐜板満璁块棶锛堝闇€锛?
```
P: 3009 10.83.99.185 root/Huawei@123  container hot128
D: 3011 10.83.60.202 root/Huawei@321  container hot128
鏃ュ織: /home/z00957521/logs/server_p.{log,console.log}锛坈onsole 鍚?traceback 涓?tqdm 杩涘害锛?      /home/z00957521/logs/server_d.{log,console.log}
娉ㄦ剰: 姣忔閲嶅惎浼氭埅鏂棩蹇楋紝鍘嗗彶鍫嗘爤浼氫涪澶憋紱濡傞渶璇佹嵁璇峰厛 cp
```