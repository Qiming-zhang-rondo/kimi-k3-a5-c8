#!/usr/bin/env bash
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then echo "Use bash, do not source" >&2; return 2; fi
set -eo pipefail
umask 077
cd -- "$(dirname -- "$0")"
case "$#:${1:-}" in 0:|1:--check) ;; *) echo "Usage: bash $0 [--check]" >&2; exit 2;; esac
PYTHON=$(command -v python || command -v python3)
export DP_ADDRESS=@D_ADDR@
export DP_SIZE=8
export TP_SIZE=1
export DP_SIZE_LOCAL=8
export DP_RANK_START=0
export DP_RPC_PORT=27400
export VLLM_START_PORT=27200
export MODEL_PATH=/model
export MODEL_NAME=dsv4.1-flash
export ASCEND_VLLM_PATH=/mallm
export DG_ROOT=/mallm/experimental/dsv41_w2a8/deepgemm
export LOG_UPDATE_CONFIG_PATH=/mallm/tools/logging/update_logging_config.py
export MALLM_DSV41_ROUTED=zipahead_shared
export ENABLE_KV_POOL=0
export VLLM_ASCEND_ENABLE_DEEPGEMM_MEGAMOE=0
export HF_HUB_OFFLINE=1
export LOCAL_IP=@D_ADDR@
export NIC_NAME=enp39s0f3
export LOG_PATH=/work/trial/d
export PYTHONDONTWRITEBYTECODE=1
unset MOONCAKE_CONFIG_PATH ASCEND_AUTO_CONNECT VLLM_PORT VLLM_DP_MASTER_IP VLLM_DP_MASTER_PORT
unset VALIDATORS_CONFIG_PATH VALIDATORS_CONFIG_PATH_MESSAGES VALIDATORS_CONFIG_PATH_RESPONSES VLLM_PLUGINS
export PYTHONPATH="$ASCEND_VLLM_PATH${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONPATH="$DG_ROOT:$PYTHONPATH"
export DG_JIT_CACHE_DIR="$LOG_PATH/dg-jit"
export VLLM_CACHE_ROOT="$LOG_PATH/vllm-cache"
unset MAX_NUM_BATCHED_TOKENS MAX_NUM_SEQS
export VALIDATORS_CONFIG_PATH=${VALIDATORS_CONFIG_PATH:-${ASCEND_VLLM_PATH}/ascend_vllm/middleware/validator_config.json}
export VALIDATORS_CONFIG_PATH_MESSAGES=${VALIDATORS_CONFIG_PATH_MESSAGES:-${ASCEND_VLLM_PATH}/ascend_vllm/middleware/validator_config_messages.json}
export VALIDATORS_CONFIG_PATH_RESPONSES=${VALIDATORS_CONFIG_PATH_RESPONSES:-${ASCEND_VLLM_PATH}/ascend_vllm/middleware/validator_config_responses.json}
export VLLM_USE_V2_MODEL_RUNNER=1
export VLLM_PLUGINS=${VLLM_PLUGINS:-ascend_vllm,modelarts_ascend_kv_connector,ascend_model_loader,ascend_service_profiling,ascend_model,modelarts_general_plugin_patch}
export PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}
export TASK_QUEUE_ENABLE=${TASK_QUEUE_ENABLE:-1}
export HCCL_BUFFSIZE=${HCCL_BUFFSIZE:-1600}
export HCCL_OP_EXPANSION_MODE=${HCCL_OP_EXPANSION_MODE:-CCU_SCHED}
export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-1200}
export HCCL_EXEC_TIMEOUT=${HCCL_EXEC_TIMEOUT:-2040}
export OMP_PROC_BIND=${OMP_PROC_BIND:-false}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-10}
export VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=${VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS:-3000}
export VLLM_HTTP_TIMEOUT_KEEP_ALIVE=${VLLM_HTTP_TIMEOUT_KEEP_ALIVE:-1200}
export NOT_ALLOWED_COMPLETIONS=${NOT_ALLOWED_COMPLETIONS:-1}
export ASCEND_TRANSFER_TIMEOUT=${ASCEND_TRANSFER_TIMEOUT:-31000}
export VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT=${VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT:-600}
export VLLM_USE_FASTOKENS=${VLLM_USE_FASTOKENS:-1}
export ASCEND_LOCAL_COMM_RES='{"version":"1.3"}'
export VLLM_ASCEND_ATTN_EPILOGUE=1

# ===================== Network card and IP configuration =====================
export VLLM_HOST_IP=$LOCAL_IP
export HCCL_IF_IP=$LOCAL_IP
export GLOO_SOCKET_IFNAME=$NIC_NAME
export TP_SOCKET_IFNAME=$NIC_NAME
export HCCL_SOCKET_IFNAME=$NIC_NAME

"$PYTHON" check.py d "$@"
if [[ $# == 1 ]]; then exit 0; fi
mkdir -p -- "$(dirname -- "$LOG_PATH")"
mkdir -m 700 -- "$LOG_PATH"
export TMPDIR="$LOG_PATH/tmp"
mkdir -- "$TMPDIR"
cd -- "$LOG_PATH"

VLLM_LOGGING_CONFIG_PATH=$("$PYTHON" "$LOG_UPDATE_CONFIG_PATH" --logging-file-name "$LOG_PATH/server_d.log" --no-delete-old --output "$LOG_PATH/logging.json")
export VLLM_LOGGING_CONFIG_PATH
test -s "$VLLM_LOGGING_CONFIG_PATH"
export MAX_MODEL_LEN=${MAX_MODEL_LEN:-1048576}
export MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-1024}
export MAX_NUM_SEQS=${MAX_NUM_SEQS:-64}
export GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.92}
export BLOCK_SIZE=${BLOCK_SIZE:-128}

# ==================== vLLM startup function ====================
launch_vllm() {
    local visible_devices=$1
    local vllm_engine_port=$2
    local dp_size=$3
    local dp_rank=$4
    local dp_address=$5
    local dp_rpc_port=$6
    local tp_size=$7
    local kv_role=$8
    local kv_port=$9
    local engine_id=${10}
        KV_CONFIG="{
            \"kv_connector\": \"MooncakeHybridConnector\",
            \"kv_role\": \"$kv_role\",
            \"kv_port\": \"$kv_port\",
            \"engine_id\": \"$engine_id\",
            \"kv_connector_extra_config\": {
                \"prefill\": {\"dp_size\": 8,\"tp_size\": 1},
                \"decode\": {\"dp_size\": 8,\"tp_size\": 1}
            }
        }"
    (
        export ASCEND_RT_VISIBLE_DEVICES=$visible_devices
        exec vllm serve "${MODEL_PATH}" \
          --host $LOCAL_IP \
          --port $vllm_engine_port \
          --data-parallel-size $dp_size \
          --data-parallel-rank $dp_rank \
          --data-parallel-address $dp_address \
          --data-parallel-rpc-port $dp_rpc_port \
          --tensor-parallel-size $tp_size \
          --enable-expert-parallel \
          --seed 1024 \
          --profiler-config '{"profiler":"torch","torch_profiler_dir":"/work/profiling","torch_profiler_with_stack":false,"torch_profiler_with_memory":false}' \
          --served-model-name "${MODEL_NAME}" \
          --max-model-len ${MAX_MODEL_LEN} \
          --max-num-batched-tokens ${MAX_NUM_BATCHED_TOKENS} \
          --max-num-seqs ${MAX_NUM_SEQS} \
          --block-size ${BLOCK_SIZE} \
          --async-scheduling \
          --enable-prompt-tokens-details \
          --reasoning-parser deepseek_v41 \
          --tokenizer-mode deepseek_v41 \
          --tool-call-parser deepseek_v41 \
          --enable-auto-tool-choice \
          --no-enable-prefix-caching \
          --trust-remote-code \
          --gpu-memory-utilization ${GPU_MEMORY_UTILIZATION} \
          --no-swa-bounded-replay \
          --safetensors-load-strategy lazy \
          --middleware ascend_vllm.middleware.param_check.ValidateSamplingParams \
          --quantization deepseek_v4_fp8 \
          --speculative-config '{"num_speculative_tokens": 5,"method": "dspark"}' \
          --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
          --kv-transfer-config "${KV_CONFIG}" \
          --engram-config '{"cpu_offload": true, "dp_shared_memory": true}' \
          --additional-config '{
            "multistream_overlap_shared_expert":true,
            "combine_quant_mode": 4,
            "scheduler_config":{
              "recompute_scheduler_enable":true
            }
          }'
    ) >"$LOG_PATH/rank-$dp_rank.log" 2>&1 &
}

# ==================== Display configuration ====================
echo "=============================================="
echo "D node (Decoder) startup configuration"
echo "=============================================="
echo "DP Size: ${DP_SIZE}"
echo "TP Size: ${TP_SIZE}"
echo "DP Size Local: ${DP_SIZE_LOCAL}"
echo "DP Rank Start: ${DP_RANK_START}"
echo "DP Address: ${DP_ADDRESS}"
echo "DP RPC Port: ${DP_RPC_PORT}"
echo "VLLM Start Port: ${VLLM_START_PORT}"
echo "=============================================="

# ==================== Start processes ====================
PIDS=()
# This shell owns only the eight foreground-supervised API jobs.
cleanup() {
    trap - EXIT INT TERM HUP
    jobs -pr > "$LOG_PATH/active.pids"
    while read -r own_pid; do
        kill -TERM "$own_pid" 2>/dev/null || true
    done < "$LOG_PATH/active.pids"
    wait || true
}
trap cleanup EXIT
trap 'exit 143' TERM HUP
trap 'exit 130' INT
for i in $(seq 0 $((DP_SIZE_LOCAL - 1))); do
    DP_RANK=$((DP_RANK_START + i))
    VLLM_ENGINE_PORT=$((VLLM_START_PORT + i))
    START_DEV=$((i * TP_SIZE))
    END_DEV=$(((i + 1) * TP_SIZE - 1))
    VISIBLE_DEVICES=""
    for d in $(seq $START_DEV $END_DEV); do
        if [ -z "$VISIBLE_DEVICES" ]; then
            VISIBLE_DEVICES="$d"
        else
            VISIBLE_DEVICES="${VISIBLE_DEVICES},$d"
        fi
    done
    echo "Launching D process $i: dp_rank=$DP_RANK, port=$VLLM_ENGINE_PORT, devices=$VISIBLE_DEVICES"
    # D node parameters
    launch_vllm \
        "$VISIBLE_DEVICES" \
        "$VLLM_ENGINE_PORT" \
        "$DP_SIZE" \
        "$DP_RANK" \
        "$DP_ADDRESS" \
        "$DP_RPC_PORT" \
        "$TP_SIZE" \
        "kv_consumer" \
        "29100" \
        "8"
    PIDS+=($!)
done

echo "=============================================="
echo "D node processes started. PIDs: ${PIDS[*]}"
echo "=============================================="
echo "${PIDS[*]}" > "$LOG_PATH/launch.pids"
# An exited rank invalidates the entire EP8 group. Retain the host lock
# until the other jobs have also exited, including on a signal.
wait -n
echo "Unexpected worker exit" >&2
exit 1
