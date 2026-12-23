# hot128 鎬ц兘涓庣簿搴︽祴璇曢厤缃紙鐜板満瀹炴祴鍙ｅ緞锛?
> 閰嶅 [PD_PROXY_STARTUP.md](PD_PROXY_STARTUP.md)銆傛湰鏂囧彧璁板綍**娴嬭瘯渚?*锛坆enchmark 瀹瑰櫒锛夌殑纭畾閰嶇疆銆佸懡浠や笌宸插彇寰楃殑缁撴灉锛屼互鍙婁笅娆″仛 hot128 vs 绾?C4 瀵圭収鏃跺繀椤婚伒瀹堢殑绾︽潫銆?
## 0. 娴嬭瘯鐜

```
瀹瑰櫒鍚?    benchmark锛?009 涓婏紝涓?hot128 鍚屼竴瀹夸富鏈猴級
闀滃儚       z00957521-dev/glm_poc:v0.30.0_hot128_bench_aisbench3.1_aiperf0.15_20261217
蹇呴渶鍙傛暟   -v /data:/data                       鈫?tokenizer/妯″瀷闇€瑕?           -e TORCH_DEVICE_BACKEND_AUTOLOAD=0   鈫?鍚﹀垯 torch_npu 鍔犺浇 libascend_hal.so 澶辫触
宸ュ叿       ais_bench 3.1.0锛堟簮鐮?/tmp/aisbench锛屽彲缂栬緫瀹夎锛?           aiperf 0.15.0
琚祴妯″瀷   /data/models/GLM-5.3-w4a4c4-mxfp4-0902锛坰erved name = glm锛?鍏ュ彛       http://172.16.0.42:19800锛圥D Proxy锛屼笉瑕佺洿杩?8666/8667锛?```

---

## 1. 鎬ц兘娴嬭瘯閰嶇疆锛坅iperf锛?
### 1.1 鍛戒护

```bash
# 鈶?鍗曞苟鍙戝熀绾匡紙涓庢渶鏂?ON 14.15 ms 鍚屽彛寰勶紝鎺ㄨ崘浣滀负涓诲鐓э級
docker exec -it benchmark aiperf profile \
  --url http://172.16.0.42:19800 --model glm \
  --tokenizer /data/models/GLM-5.3-w4a4c4-mxfp4-0902 \
  --endpoint-type chat --streaming \
  --concurrency 1 --warmup-request-count 1 --request-count 50 \
  --isl 11452 --osl 720 \
  --extra-inputs ignore_eos:true \
  --ui-type simple \
  --output-artifact-dir /tmp/aiperf_c1

# 鈶?澶氬苟鍙戝悶鍚愶紙DP8 瑙ｇ爜渚э紝>=8 鎵嶆湁鎰忎箟锛?docker exec -it benchmark aiperf profile \
  --url http://172.16.0.42:19800 --model glm \
  --tokenizer /data/models/GLM-5.3-w4a4c4-mxfp4-0902 \
  --endpoint-type chat --streaming \
  --concurrency 8 --warmup-request-count 1 --request-count 32 \
  --isl 11452 --osl 720 \
  --extra-inputs ignore_eos:true \
  --ui-type simple \
  --output-artifact-dir /tmp/aiperf_c8
```

### 1.2 鍙傛暟璇箟锛堝鏄撻敊鐨勪笁涓級

| 鍙傛暟 | 璇箟 | 瀹炴祴褰卞搷 |
|---|---|---|
| `--concurrency N` | 缁存寔 N 鏉″湪閫旓紝瀹屾垚涓€鏉＄珛鍗宠ˉ涓€鏉?| N=1 鏃跺閽熸椂闂?鈮?寤惰繜涔嬪拰锛涘彲鐢ㄤ骇鐗╅噷鐨?`Effective Concurrency` 楠岃瘉鏄惁鐪熺敓鏁?|
| `--request-count M` | **璁″叆缁熻**鐨勮姹傛暟锛堜笉鍚?warmup锛?| 鏈嶅姟鍣ㄥ疄闄呮帴鏀?= M + `--warmup-request-count` |
| `--isl / --osl` | 绮剧‘杈撳叆/杈撳嚭 token 鏁?| 涓嶅甫 `ignore_eos` 鏃舵帹鐞嗘ā鍨嬩細鎻愬墠 EOS锛屽疄娴?OSL avg 浠?686.78锛坧50 720銆乵in 19锛夆啋 TPOT/鍚炲悙鍙ｅ緞澶辩湡 |
| `--ui-type simple` | TQDM 杩涘害鏉?| 闈?TTY 涓嬮粯璁?`none`锛岃繖灏辨槸"鐪嬩笉鍒板疄鏃剁粨鏋?鐨勫師鍥狅紱`docker exec -it` + 璇ュ弬鏁版墠鏈夎繘搴?|
| `--extra-inputs ignore_eos:true` | 鍥哄畾杈撳嚭闀垮害 | 浼?JSON 鎴?`key:value` 鍧囧彲 |

### 1.3 宸插彇寰楃殑缁撴灉

**鍗曞苟鍙戯紙ON锛孖SL 11452锛岃蛋 Proxy锛屾棤 ignore_eos锛?*

| 鎸囨爣 | avg | p50 | p90 | p99 |
|---|---|---|---|---|
| TTFT (ms) | 3607.79 | 3656.24 | 3727.40 | 3822.45 |
| Inter-token latency / TPOT (ms) | **14.337** | 14.119 | 15.720 | 20.432 |
| Request latency (ms) | 13353.57 | 13580.28 | 14670.19 | 16405.59 |
| Output sequence length | 686.78 | 720 | 720 | 720 |

```
Effective Concurrency        1.00
Prefill throughput           857.20 tok/s
Decode throughput            51.33 tok/s锛堝崟娴侊級
Total throughput             908.53 tok/s
completed_request_count      50 / 50锛? 澶辫触锛?```

**32 骞跺彂 burst锛圤N锛夆啋 澶辫触锛屾暟鎹笉鍙敤**

```
dispatch pattern : concurrency_burst锛?0 鏉＄灛闂村叏鍙戯級
缁撴灉             : sent=50 completed=50 cancelled=0 worker_errors=50
                   elapsed 4.93s锛宻uccess_records=0
鏈嶅姟渚?          : P 鍦?sfa_v1.py:1342 _q_proj_and_k_up_proj OOM锛?50 MiB锛?                   85.49 GiB 宸插垎閰?/ 267.64 MiB 绌洪棽锛宯um_running_reqs=32锛?```

缁撹锛?*32 骞跺彂 burst 鍦ㄥ綋鍓?P 閰嶇疆锛坢ax_num_seqs=32銆乧hunk 1024銆乽til 0.88锛変笅涓嶅彲杈?*銆傝璺戝骞跺彂鍏堢敤 `--concurrency 8`锛屽苟鍏堟妸 P 鐨?`max_num_seqs` 闄嶅埌璁よ瘉鍊硷紙Codex 寰呯瓟锛夈€?
### 1.4 缁撴灉鏂囦欢浣嶇疆

```
<out>/profile_export_aiperf.json        缁撴瀯鍖栨寚鏍囷紙鏈枃鏁板瓧閮芥潵鑷繖閲岋級
<out>/profile_export_console.txt        缁堢姹囨€昏〃锛堝惈 Effective Concurrency锛?<out>/profile_export_aiperf.csv
<out>/logs/aiperf.log                   杩囩▼鏃ュ織锛坰tall/abort 鍘熷洜鍦ㄨ繖锛?```

鍒よ椤哄簭锛氬厛鐪?`Effective Concurrency` 鏄惁绛変簬璁惧畾鍊?鈫?鍐嶇湅 `output_sequence_length` 鏄惁绛変簬 OSL锛堝惁璇存槑 ignore_eos 娌″姞锛夆啋 鏈€鍚庣湅 TTFT/TPOT/鍚炲悙銆俙error_request_count > 0` 鍒欒缁勪綔搴熴€?
---

## 2. 绮惧害娴嬭瘯閰嶇疆锛坅is_bench / GPQA-Diamond锛?
### 2.1 鏁版嵁闆?
```
浣嶇疆     /tmp/aisbench/ais_bench/datasets/gpqa/
鏂囦欢     gpqa_diamond.csv锛?98 棰橈紝鏈瀹為檯浣跨敤锛?         gpqa_main.csv / gpqa_extended.csv / gpqa_experts.csv
鏉ユ簮     http://opencompass.oss-cn-shanghai.aliyuncs.com/datasets/data/gpqa.zip
鑾峰彇     闇€璧拌璇佷唬鐞嗕笅杞藉悗瑙ｅ帇鍒颁笂杩扮洰褰?鏍￠獙     GPQADataset.load(path="ais_bench/datasets/gpqa/", name="gpqa_diamond.csv")
         鈫?ROWS: 198, COLS: question/A/B/C/D/answer
```

`ais_bench` 鐢?`get_data_path()` 瑙ｆ瀽鐩稿璺緞锛岃惤鍦?*婧愮爜鏍圭洰褰?*锛坄/tmp/aisbench`锛変笅锛屽洜姝ゅ繀椤绘槸 `ais_bench/datasets/gpqa/`銆?
### 2.2 妯″瀷閰嶇疆锛坄/tmp/aisbench/ais_bench/benchmark/configs/models/vllm_api/vllm_api_general_chat.py`锛?
```python
models = [dict(
    attr="service", type=VLLMCustomAPIChat, abbr="vllm-api-general-chat",
    path="", model="glm", stream=False, request_rate=0, use_timestamp=False,
    retry=3, api_key="EMPTY",
    host_ip="172.16.0.42", host_port=19800,        # 鈫?蹇呴』 19800锛圥roxy锛?    url="", max_out_len=40960, batch_size=8, trust_remote_code=False,
    generation_kwargs=dict(temperature=1.0, top_p=0.95, ignore_eos=False),
    pred_postprocessor=dict(type=extract_non_reasoning_content),
)]
```

瑕佺偣锛?
```
temperature=1.0 + top_p=0.95    鈫?閲囨牱鏂瑰樊澶э紝涓よ疆宸?2.53 鐐癸紙瑙?2.4锛?max_out_len=40960               鈫?缁欐帹鐞嗛摼鐣欓暱搴︼紝鐭簡浼氭埅鏂鑷撮敊绛?pred_postprocessor              鈫?鍓ユ帀 reasoning锛屽彧鍙栨渶缁堢瓟妗堝啀鍒ゅ垎
host_port=19800                 鈫?763 琛屾棩蹇楅噷鍑虹幇杩囪闀滃儚閲岀殑 8666 瑕嗙洊鍥炲幓鐨勬儏鍐碉紝
                                  鍚姩鍓嶇敤 grep 澶嶆牳
```

### 2.3 鏁版嵁闆嗛厤缃紙`.../configs/datasets/gpqa/gpqa_gen_0_shot_str.py`锛?
```
0-shot锛宲rompt 涓?棰樺共 + (A)(B)(C)(D) 鍥涗釜閫夐」锛?骞惰姹傝緭鍑?"The correct answer is (X)"
璇勫垎 first_option_postprocess(options='ABCD')锛岀簿纭尮閰嶉€夐」瀛楁瘝
閫夐」椤哄簭鎸?cnt%4 杞崲锛圓BCD/BCDA/CDAB/DABC锛変互鎶垫秷浣嶇疆鍋忕疆
```

### 2.4 鍛戒护涓庣粨鏋?
```bash
docker exec benchmark bash -c 'cd /tmp && ais_bench \
  --models vllm_api_general_chat \
  --datasets gpqa_gen_0_shot_str \
  --mode all --debug \
  --max-num-workers 8 \
  --work-dir /tmp/gpqa_result'
```

| 杞 | 鐩綍 | 鏃堕棿绐?| GPQA-Diamond |
|---|---|---|---|
| 1 | `/tmp/gpqa_result/20261218_183059` | 18:30:59 鈫?19:49锛堢害 78 min锛?| **91.92%**锛?82/198锛?|
| 2 | `/tmp/gpqa_result_r2/20261218_201313` | 20:13 鈫?21:35锛堢害 82 min锛?| **89.39%**锛?77/198锛?|

涓よ疆鍏ㄧ▼鏈嶅姟鍋ュ悍锛圥/D/proxy 鍧?200锛夛紝`NPU out of memory = 0`銆乣PrefixWorkerError = 0` 鈥斺€?璇存槑 hot128 鐨?PD 鏁版嵁閫氳矾鍦?*鎸佺画浣庡苟鍙戞帹鐞?*涓嬬ǔ瀹氾紝鏁呴殰鍙嚭鐜板湪 32 骞跺彂 burst銆?
**鏂瑰樊蹇呴』璁颁綇**锛氬悓閰嶇疆鍚屾暟鎹泦锛屼袱杞樊 **2.53 涓偣**銆傚洜姝わ細

```
鍗曡疆绮惧害涓嶈冻浠ユ敮鎾?hot128 vs 绾?C4 鐨?A/B 缁撹
鈫?瑕佷箞 temperature=0锛堟垨 0.6锛夊帇鏂瑰樊锛岃涔堟瘡缁?3 杞彇鍧囧€?鈫?鎶ュ憡蹇呴』鍐欐竻鐢ㄤ簡鍝鍗忚
```

---

## 3. hot128 vs 绾?C4 鐨勫鐓у彛寰勶紙涓嬫鐓ф鎵ц锛?
### 3.1 蹇呴』鍏堢籂姝ｇ殑鍘嗗彶鏁板瓧

| 鏁板瓧 | 鍑哄 | 闂 |
|---|---|---|
| ON 22.3 ms / OFF 14.55 ms锛?53.3%锛?| `E2E_HOTPATH_PERF_TASK.md` | 鑰佹瀯寤猴紱涓?ON 鏄?APC slots16銆丱FF 鏄?APC slots0锛?*闈炲崟鍙橀噺** |
| ON 23.5 ms | `ee90990` TPOT 鎶ュ憡 | 鍗曡噦锛屾棤鍚岃疆 OFF锛涘鎴风骞跺彂 1銆両SL/OSL 13513/720 |
| "hot128 绠楀瓙蹇?38%"锛?0.31 vs 80.99 碌s锛?| `fair_ab_20rounds.json` | 姣旈敊浜嗗璞★細80.99 鏄?*鏈敤 split4** 鐨勬棫 C4銆傚悓鍙樹綋鍐?W0=46.87 碌s vs W128=50.31 碌s锛?*hot128 鍙嶈€屾參 7.3%** |

### 3.2 姝ｇ‘鐨勫鐓ц缃?
```
ON  : sfa_recent128.window = 128锛屽叾浣欏叏閮ㄤ负鐜板満閰嶇疆
OFF : sfa_recent128.window = 0锛堜繚鐣欏畬鏁村璞★紝涓嶅緱鍒犻敭锛岄伩鍏?鏈樉寮忛厤缃?璇垽锛?
蹇呴』淇濇寔瀹屽叏鐩稿悓鐨勯」锛?  鏋勫缓涓庡唴鏍?.so锛堝悓涓€ SHA256锛夈€佹ā鍨?閲忓寲/QLI銆丟raph 涓?MTP(spec)銆?  TP/DP銆丳D connector/瑙掕壊/绔彛銆丼tore/APC 寮€鍏炽€?  P 鐨?chunk 闄愬埗锛坢ax_query_chunk / long-prefill-token-threshold锛夈€?  鏄惧瓨 util銆乧ache 鍒濆鐘舵€?```

Codex 鐨?matched 宸ュ叿锛堝彧鏀归厤缃紝涓嶅惎鍋滄湇鍔★級锛?
```bash
python framework_integration/prepare_matched_c4_config.py \
  --input /瀹為檯/P-recent-working.json --output /鏂扮洰褰?P-c4-1024-32.json
python framework_integration/prepare_matched_c4_config.py \
  --input /瀹為檯/D-recent-working.json --output /鏂扮洰褰?D-c4-matched.json \
  --preserve-token-budget
```

### 3.3 娴嬮噺鐭╅樀锛堟渶灏忛泦锛屽埆鍐嶅鐑ф満鏃讹級

| 缁?| 瀹㈡埛绔苟鍙?| 璇锋眰 | ISL/OSL | 鐩殑 |
|---|---|---|---|---|
| ON | 1 | 50 | 11452 / 720 | 涓?14.15 ms 鍚屽彛寰?|
| OFF | 1 | 50 | 11452 / 720 | 鍞竴鑳界洿鎺ュ鐓х殑鍗曟祦寤惰繜 |
| ON | 8 | 32 | 11452 / 720 | 鍚炲悙锛圖P8 鎵撴弧锛?|
| OFF | 8 | 32 | 11452 / 720 | 鍚炲悙瀵圭収 |

瑙勫垯锛?
```
1. 鍚屼竴鏈嶅姟鍐呭垏鎹㈠帇娴嬪苟鍙戜笉闇€瑕侀噸鍚紝浣?ON/OFF 蹇呴』鍚勮捣涓€濂楄繘绋?2. 涓嶅厑璁告嬁 OFF 鐨勫苟鍙?8 鍘绘瘮 ON 鐨勫苟鍙?1
3. ignore_eos 蹇呴』涓や晶涓€鑷达紙鍚﹀垯 OSL 涓嶅悓锛屽悶鍚愪笉鍙瘮锛?4. 鎶ユ暟蹇呴』甯︼細Effective Concurrency銆佽緭鍑?token 鏁般€乀TFT/TPOT/鍚炲悙銆?   璇锋眰鎴愬姛鏁般€丳 鐨勫彲鐢?KV blocks 涓庡悇鍗?HBM
5. cold 璇锋眰涓庡叡浜墠缂€鍛戒腑璇锋眰鍒嗗紑缁熻锛圓PC 鍛戒腑浼氭敼鍙樺緟绠?token 鏁帮級
```

### 3.4 褰撳墠杩樼己鐨?
```
鉁?OFF锛堢函 C4锛夌殑鏈嶅姟绾ф暟瀛?鈥斺€?鍚岃疆浠庢湭娴嬭繃
鉁?浠讳綍涓€渚х殑澶氬苟鍙戝悶鍚愭暟瀛楋紙32 骞跺彂 burst 宸茶瘉鏄庝細 OOM锛?鉁?绮惧害 A/B 鐨?OFF 涓€渚э紝浠ュ強鍥哄畾閲囨牱鍗忚鐨勯噸澶嶈疆娆?```