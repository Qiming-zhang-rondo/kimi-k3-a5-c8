# hot128 1P1D 鐜板満鍚姩鍛戒护锛圥 / D / PD-Proxy锛?
> 璁板綍 2026-12-16 ~ 12-18 瀹為檯璺戦€?hot128 绔埌绔紙GPQA 91.92% / 89.39%锛屽崟骞跺彂 TPOT 14.15 ms锛夋椂浣跨敤鐨勫惎鍔ㄦ柟寮忋€?> 鎵€鏈夊懡浠ら兘鍦ㄥ鍣?`hot128` 鍐呮墽琛岋紱瀹瑰櫒鐢辩敤鎴锋墜鍔ㄧ鐞嗭紝绂佹鑴氭湰鑷姩鍚仠鏈嶅姟銆?
## 0. 鎷撴墤

```
             瀹㈡埛绔?               鈹? http://172.16.0.42:19800
               鈻?      鈹屸攢鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹?      鈹? PD Proxy           鈹? route-server (3009 瀹瑰櫒 hot128 鍐?
      鈹? /opt/route_server/ 鈹? port 19800
      鈹斺攢鈹€鈹€鈹€鈹€鈹€鈹攢鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹?             鈹?prefill 璇锋眰      鈹?decode 璇锋眰 + KV 鎷夊彇
             鈻?                  鈻?    鈹屸攢鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹?  鈹屸攢鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹?    鈹?P (3009)       鈹?  鈹?D (3011)       鈹?    鈹?172.16.0.42    鈹?  鈹?172.16.0.59    鈹?    鈹?TP8 / DP1      鈹?  鈹?DP8 脳 TP1      鈹?    鈹?8666           鈹?  鈹?8667           鈹?    鈹?Mooncake master鈹傗梽鈹€鈹€鈹?Mooncake client鈹?    鈹?50088          鈹?  鈹?鎸囧悜 P:50088   鈹?    鈹斺攢鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹?  鈹斺攢鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹€鈹?```

P 涓?D 蹇呴』鐢?*鍚屼竴浠藉唴鏍?.so銆佸悓涓€ SHA256**锛堟湰娆′负 `fcec538faa5fabc10eeaf31d898f8a509ccf39c8a51676cc525899c323518172`锛夈€?
---

## 1. 鍚姩椤哄簭锛堜弗鏍兼寜姝ら『搴忥級

```
鈶?P 鐨?Mooncake master
鈶?P 鏈嶅姟 鈫?绛?/health = 200
鈶?D 鏈嶅姟 鈫?绛?/health = 200
鈶?PD Proxy 鈫?绛?decode 鍙樻垚 available
```

椤哄簭閿欎細寰楀埌涓ょ被鍋囨晠闅滐細D 鍦?P 鏈氨缁椂鎷変笉鍒?KV锛汸roxy 鍦ㄤ换涓€绔湭灏辩华鏃舵妸璇ヨ鑹叉案涔呮爣鎴?`fault`銆?
---

## 2. P 鑺傜偣锛?009 / 10.83.99.185锛屽鍣?hot128锛?
```bash
# 鈶?娓呯悊娈嬬暀锛堝繀椤诲厛鍋氾紝鍚﹀垯鏂版棫瀹炰緥鎶㈠崱蹇?OOM锛?docker exec hot128 bash -c 'pkill -9 -f vllm 2>/dev/null; pkill -9 -f VLLM 2>/dev/null; true'
ps aux | grep -E 'VLLM::|vllm serve' | grep -v grep | grep -v defunct | awk '{print $2}' | xargs -r kill -9
sleep 20
docker exec hot128 bash -c 'pgrep -fc "vllm serve" || echo 0'   # 鏈熸湜 0
npu-smi info -t proc-mem -i 0 | grep -c "Process id"            # 鏈熸湜 0

# 鈶?Mooncake master
docker exec -d hot128 bash /home/z00957521/a5_1p1d/mooncake_server.sh
sleep 3 && ss -tlnp | grep 50088                                # 鏈熸湜鐪嬪埌 LISTEN

# 鈶?P 鏈嶅姟
docker exec -d hot128 bash /home/z00957521/launch_hot_p.sh

# 鈶?瑙傚療
docker exec -it hot128 tail -F /home/z00957521/logs/server_p.console.log
watch -n 10 'curl -s -o /dev/null -w "%{http_code}\n" http://localhost:8666/health'
```

P 渚у叧閿敓鏁堝弬鏁帮紙鍦?`launch_hot_p.sh` 涓?`a5_1p1d/run_p_hot128.sh` 鍐咃級锛?
```
TP_SIZE=8            DP_SIZE=1        DP_SIZE_LOCAL=1
LOCAL_IP=172.16.0.42 DP_ADDRESS=172.16.0.42
GPU_MEMORY_UTILIZATION=0.88            鈫?鍙厑璁稿嚭鐜颁竴琛?MAX_NUM_BATCHED_TOKENS=32000
MAX_NUM_SEQS=32
SERVE_PORT=8666       KV_PORT=30100    ENGINE_ID=1
--long-prefill-token-threshold 1024     鈫?涓?max_query_chunk 瀵归綈

additional_config 鍐?sfa_recent128:
  window=128, prefix_cache_slots=16, execution=serving,
  preprocess=preserve, reader=single_pass,
  single_pass_kernel=batched_kv_split4, max_query_chunk=1024,
  source_root=/tmp/sfa_merge_src_upload,
  library_dir=/tmp/hot128_serving/reader-build-p-nopack,
  diagnostics_path=/tmp/hot128_serving/layers
```

**鐏板尯鎻愰啋**锛歚--max-num-batched-tokens` 涓?`--long-prefill-token-threshold` 蹇呴』钀藉湪 **鍚屼竴鏉＄画琛?* 涓婏紱鏇惧湪涓よ€呬箣闂存彃鍏ョ┖琛屽鑷?bash 缁鏂紑锛宍--tensor-parallel-size` 鍙婁箣鍚庡叏閮ㄥ弬鏁颁涪澶憋紝鏈嶅姟閫€鍖栦负 TP=1 鍗曡繘绋嬪苟鍦ㄦ潈閲嶉樁娈?OOM銆?
---

## 3. D 鑺傜偣锛?011 / 10.83.60.202锛屽鍣?hot128锛?
```bash
# 鈶?娓呯悊
docker exec hot128 bash -c 'pkill -9 -f vllm 2>/dev/null; pkill -9 -f VLLM 2>/dev/null; true'
ps aux | grep -E 'VLLM::|vllm serve' | grep -v grep | grep -v defunct | awk '{print $2}' | xargs -r kill -9
sleep 20
docker exec hot128 bash -c 'pgrep -fc "vllm serve" || echo 0'   # 鏈熸湜 0

# 鈶?D 鏈嶅姟锛圡ooncake 鎸囧悜 P 鐨?50088锛?docker exec -d hot128 bash /home/z00957521/launch_hot_d.sh

# 鈶?瑙傚療
docker exec -it hot128 tail -F /home/z00957521/logs/server_d.console.log
watch -n 10 'curl -s -o /dev/null -w "%{http_code}\n" http://localhost:8667/health'
```

D 渚у叧閿敓鏁堝弬鏁帮細

```
TP_SIZE=1             DP_SIZE=8        DP_SIZE_LOCAL=8
LOCAL_IP=172.16.0.59  DP_ADDRESS=172.16.0.59     鈫?蹇呴』鎸囧悜 D 鑷繁锛屼笉鑳藉～ P
SERVE_PORT=8667       KV_PORT=30300
enable_dsa_cp=false
sfa_recent128.preprocess = "serving_native"        鈫?D 蹇呴』鏄惧紡鎸囧畾
```

`DP_ADDRESS` 濉垚 P 鐨?IP 浼氬鑷?D 鍗″湪 `FlashComm1 is disabled` 鍙捣 1/8 鍗★紱濉嚜宸辨墠 8/8銆?
---

## 4. PD Proxy 鍚姩鍛戒护锛堟湰娆″疄闄呬娇鐢級

route-server 鍦?**3009 鐨?hot128 瀹瑰櫒鍐?* 鍚姩锛岄厤缃洰褰曞繀椤讳綔涓哄伐浣滅洰褰曪紝鍚﹀垯璇讳笉鍒?`route-server.yaml`銆?
```bash
docker exec -d hot128 bash -c '
  export PREFILL_HOSTS="172.16.0.42" PREFILL_PORTS="8666"
  export DECODE_HOSTS="172.16.0.59"  DECODE_PORTS="8667"
  export PROXY_PORT=19800
  bash /home/z00957521/a5_1p1d/run_rs.sh
'
```

绛?5 绉掑悗楠岃瘉锛?
```bash
curl -s -o /dev/null -w 'proxy:%{http_code}\n' http://172.16.0.42:19800/version
docker exec -it hot128 tail -F /data/logs/glm-53/1p1d/rs/route-server.log
```

鍏抽敭璺緞涓庣鍙ｏ細

```
浜岃繘鍒?  /opt/route_server/route_server/route-server
閰嶇疆     /opt/route_server/route_server/route-server/config/route-server.yaml
鏃ュ織     /data/logs/glm-53/1p1d/rs/route-server.log
鐩戝惉     19800锛堝澶栧敮涓€鍏ュ彛锛屽帇娴嬩笌绮惧害閮芥墦杩欓噷锛屼笉瑕佺洿杩?8666/8667锛?```

閲嶅惎 Proxy锛堟竻鎺夊疄渚嬫晠闅滅姸鎬侊級鏃跺悓鏍峰厛鍋滃啀璧凤細

```bash
docker exec hot128 bash -c 'pkill -9 -f route-server; true'
sleep 3
docker exec -d hot128 bash -c '
  export PREFILL_HOSTS="172.16.0.42" PREFILL_PORTS="8666"
  export DECODE_HOSTS="172.16.0.59"  DECODE_PORTS="8667"
  export PROXY_PORT=19800
  bash /home/z00957521/a5_1p1d/run_rs.sh
'
sleep 8
```

---

## 5. 涓夌楠岃瘉 + 鍐掔儫

```bash
# 涓夌鍋ュ悍
docker exec benchmark bash -c '
curl -s -o /dev/null -w "P:%{http_code}\n"     --max-time 5 http://172.16.0.42:8666/health
curl -s -o /dev/null -w "D:%{http_code}\n"     --max-time 5 http://172.16.0.59:8667/health
curl -s -o /dev/null -w "proxy:%{http_code}\n" --max-time 5 http://172.16.0.42:19800/version
'

# 鐭姹傦紙楠岃瘉 PD 閾捐矾绔埌绔級
docker exec benchmark curl -s --max-time 120 http://172.16.0.42:19800/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"glm","messages":[{"role":"user","content":"1+1=?"}],"max_tokens":32,"temperature":0}'

# D 鏄惁鐪熺殑鏀跺埌锛堢湡瀹炴棩蹇楁槸 server_d.log锛宑onsole.log 閲屾槸 tqdm 杩涘害锛?docker exec hot128 bash -c 'grep "POST /v1/chat/completions" /home/z00957521/logs/server_d.log | tail -1'
```

---

## 6. 鎬ц兘涓庣簿搴﹀懡浠?
```bash
# 鍗曞苟鍙戝熀绾匡紙涓庢渶鏂?ON 14.15ms 鍚屽彛寰勶級
docker exec -it benchmark aiperf profile \
  --url http://172.16.0.42:19800 --model glm \
  --tokenizer /data/models/GLM-5.3-w4a4c4-mxfp4-0902 \
  --endpoint-type chat --streaming \
  --concurrency 1 --warmup-request-count 1 --request-count 50 \
  --isl 11452 --osl 720 --extra-inputs ignore_eos:true --ui-type simple \
  --output-artifact-dir /tmp/aiperf_c1

# 绮惧害 GPQA-Diamond锛?98 棰橈級
docker exec benchmark bash -c 'cd /tmp && ais_bench \
  --models vllm_api_general_chat --datasets gpqa_gen_0_shot_str \
  --mode all --debug --max-num-workers 8 --work-dir /tmp/gpqa_result'
```

---

## 7. 宸茬煡鏁呴殰涓庡垽鎹紙閮藉疄闄呰俯杩囷級

| 鐜拌薄 | 鐪熷洜 | 澶勭悊 |
|---|---|---|
| Proxy 鏃ュ織鍙嶅 `zero instance is healthy for role decode`銆丏 鏀朵笉鍒拌姹?| 鎭㈠鎺㈡椿璇锋眰璧?P鈫扗 鍏ㄩ摼璺紝`hang-probe-timeout-ms=10000` 鍦?P 琚帇婊℃椂蹇呯劧瓒呮椂锛孌 琚案涔呴攣鍦?`fault` | 鍋滃帇娴嬭 P 绌洪棽鍚庨噸鍚?Proxy锛涙垨璋冨ぇ `hang-probe-timeout-ms` / `max-consecutive-invalid-probes` |
| D 鍙捣 1/8 鍗★紝鍗″湪 `FlashComm1 is disabled` | `DP_ADDRESS` 濉垚 P 鐨?IP | 鏀规垚 D 鑷繁鐨?IP |
| P 鏉冮噸闃舵 OOM锛宍world_size=1`銆乣uniproc_executor` | 鍚姩鑴氭湰缁琚┖琛屾墦鏂紝TP/DP 鍙傛暟涓㈠け | 鍙傛暟骞跺埌鍚屼竴琛岋紝`grep -n` + `cat -A` 澶嶆牳 |
| 32 骞跺彂 burst 鍚?P OOM锛?50 MiB @ `sfa_v1.py:1342 _q_proj_and_k_up_proj`锛?| 32 璇锋眰 脳 1024 chunk 鐨勬縺娲婚泦瓒呴绠?4.75 GiB | 闄?`max_num_seqs`锛堣璇佸€煎緟瀹氾級锛涗笌 all_gather 琛ヤ竵鏃犲叧 |
| `occupy_task` 鍗犳弧 8 鍗★紙85 GB/鍗★級 | 绔欑偣鐩戞帶鍦ㄥ崱绌洪棽 30 鍒嗛挓鍚庤嚜鍔ㄥ崰鍗?| `bash /root/occupy_unified/occupy_launch.sh stop-all` |
| 鐪嬫棩蹇楃湅涓嶅埌鏂板唴瀹?| `tail -f` 璺熸棫 inode锛涢噸鍚細杞浆/鎴柇 | 鐢?`tail -F`锛涘穿婧冨墠鍏?`cp` 涓€浠界暀璇?|

鏃ュ織鍒嗗伐锛?
```
server_p.log / server_d.log            鈫?缁撴瀯鍖?INFO锛圚TTP 鐘舵€併€佸绾﹂敊璇級
server_p.console.log / ...console.log  鈫?traceback銆丱OM銆乼qdm 鍔犺浇杩涘害鏉?/data/logs/glm-53/1p1d/rs/route-server.log 鈫?Proxy 娲惧彂涓庡疄渚嬪仴搴峰垽瀹?```