#!/bin/bash
set -euo pipefail
role=${1:?p, d or rs}
repo=swr.ap-southeast-1.myhuaweicloud.com/infer-turbo/mxllm-dev
case "$role" in
p) hash=51b4fbd109600935f0232973fc25cc52cabc1cac755fee9fa7a5199000379152;;
d) hash=003e214178cc74da472cd295b15d804bfdbad4f2abb58c00cd32c787b559d813;;
rs) exec docker exec -d dsv41-p /usr/local/bin/dsv41-serve rs;;
*) exit 2;;
esac
image=$repo@sha256:$hash
docker image inspect "$image" >/dev/null 2>&1 || docker pull "$image"
if [[ ${2:-} == pull ]];then exit 0;fi
: "${P_ADDR:?set P_ADDR}" "${D_ADDR:?set D_ADDR}" "${DS_NIC:?set DS_NIC}" "${MODEL_DIR:?set MODEL_DIR}"
info=${HCCL_INFO:-/etc/hccl_rootinfo.json}
if [[ -z ${HCCL_INFO:-} && -f /etc/deepinfer-hccl-rootinfo-local.json ]];then info=/etc/deepinfer-hccl-rootinfo-local.json;fi
test -s "$MODEL_DIR/config.json";test -s "$info"
out=$(mktemp -d "${RUN_PARENT:-/mnt/paas}/ds41-$role.XXXXXXXX")
echo "$out"
args=(--runtime runc --network host --shm-size 512g -e P_ADDR -e D_ADDR -e DS_NIC -v "$MODEL_DIR:/model:ro" -v "$out:/work" -v "$info:/etc/hccl_rootinfo.json:ro")
for file in /etc/hccn.conf /etc/cloud/topo /usr/lib64/urma /usr/lib64/liburma.so.0.0.3 /usr/lib64/liburma_common.so.0.0.1 /usr/lib64/libnl-3.so.200 /usr/lib64/libnl-route-3.so.200 /usr/lib64/libibverbs.so.1 /usr/bin/urma_admin /usr/local/sbin/npu-smi /usr/local/Ascend/driver /etc/ascend_install.info /usr/local/dcmi /usr/local/bin/npu-smi;do
 if [[ -e "$file" ]];then args+=(-v "$file:$file:ro");fi
done
for dev in davinci{0..7} davinci_manager hisi_hdc devmm_svm ubagg ubcore ummu uburma hisi_soc_cache_mgmt;do
 if [[ -e "/dev/$dev" ]];then args+=(--device="/dev/$dev");fi
done
exec docker run -d --name "dsv41-$role" "${args[@]}" "$image" "$role"
