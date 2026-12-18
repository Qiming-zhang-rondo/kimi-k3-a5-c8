#!/usr/bin/env bash
if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then echo "Use bash, do not source" >&2; return 2; fi
set -eo pipefail
umask 077
cd -- "$(dirname -- "$0")"
case "$#:${1:-}" in 0:|1:--check) ;; *) echo "Usage: bash $0 [--check]" >&2; exit 2;; esac
PYTHON=$(command -v python || command -v python3)
export PROXY_PORT=27500
export PROXY_HOST=127.0.0.1
export RS_SOURCE=/rs
export PROXY_OPS_PORT=27510
export DEFAULT_PREFILLER_HOSTS=@P_ADDR@
export DEFAULT_DECODER_HOSTS=@D_ADDR@
export PREFILL_DP_SIZE=8
export DECODE_DP_SIZE=8
export DEFAULT_PREFILLER_PORTS=27100
export DEFAULT_DECODER_PORTS=27200
export LOCAL_IP=@P_ADDR@
export NIC_NAME=enp39s0f3
export LOG_PATH=/work/trial/rs
export PYTHONDONTWRITEBYTECODE=1
"$PYTHON" check.py rs "$@"
if [[ $# == 1 ]]; then exit 0; fi
export TMPDIR="$LOG_PATH/tmp"
mkdir -- "$TMPDIR"
cd -- "$LOG_PATH"
unset http_proxy HTTP_PROXY https_proxy HTTPS_PROXY all_proxy ALL_PROXY
unset ETCD_ENDPOINTS ENCODE_SERVERS MOE_SERVERS USE_DOMAIN_FOR_LEADER DOMAIN
export RS_INSTALL_DIR="$LOG_PATH/install"
export LOG_FILE_PATH="$LOG_PATH/route-server.log"
export ROUTE_SERVER_PATH="$LOG_PATH/route_server"
mkdir -- "$RS_INSTALL_DIR"
cd -- "$ROUTE_SERVER_PATH"
build_server_list() {
    local hosts="$1"
    local base_port="$2"
    local dp_size="$3"
    local result=""

    for host in $hosts; do
        for ((i = 0; i < dp_size; i++)); do
            local port=$((base_port + i))
            result="${result:+$result,}${host}:${port}"
        done
    done
    echo "$result"
}

export PREFILL_SERVERS=$(build_server_list "$DEFAULT_PREFILLER_HOSTS" "$DEFAULT_PREFILLER_PORTS" "$PREFILL_DP_SIZE")
export DECODE_SERVERS=$(build_server_list "$DEFAULT_DECODER_HOSTS" "$DEFAULT_DECODER_PORTS" "$DECODE_DP_SIZE")
# Set the maximum concurrency based on the number of Decode servers
RS_MAX_CONCURRENCY=512
echo "set max concurrency to $RS_MAX_CONCURRENCY"
sed -i "s/max-concurrent-requests: 10000/max-concurrent-requests: $RS_MAX_CONCURRENCY/" route-server-template.yaml
sed -i 's/scheduler-name: apc/scheduler-name: least-requests/' route-server-template.yaml
sed -i "/.*check_kv_transfer_params.*/d" pipelines/pd_separate.yaml

grep -q 'max-concurrent-requests: 512' route-server-template.yaml
grep -q 'scheduler-name: least-requests' route-server-template.yaml
exec bash deploy.sh --host "$PROXY_HOST" --ops-port "$PROXY_OPS_PORT" --mode singleton \
    --rs_name "dsv41_$PROXY_PORT" \
    --port $PROXY_PORT \
    --infer-mode VA-PD \
    --log-file-path "$LOG_FILE_PATH"
