#!/bin/bash
# Inside disposable container only.
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
# Base image Dockerfile writes this to .bashrc, which noninteractive bash skips.
test -s /home/ma-user/AscendCloud/openssl/lib/libcrypto.so.3
test -s /home/ma-user/AscendCloud/openssl/lib/libssl.so.3
export LD_PRELOAD=/home/ma-user/AscendCloud/openssl/lib/libcrypto.so.3:/home/ma-user/AscendCloud/openssl/lib/libssl.so.3${LD_PRELOAD:+:$LD_PRELOAD}
unset TORCH_DEVICE_BACKEND_AUTOLOAD
export ASCEND_CUSTOM_OPP_PATH="/mallm/ascend_vllm/_cann_ops_custom/vendors/mxllm_dcut:/mallm/pddeps/fla_npu/opp/vendors/fla_npu_transformer${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export PYTHONPATH="/mallm:/arena:/mallm/pdenv:/mallm/pddeps:${PYTHONPATH:-}"
export MALLM_DSV41_OBSERVE_NATIVE=1
export MALLM_DSV41_PACK_LIB=/mallm/experimental/dsv41_w2a8/libdsv41_pack.so
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export HCCL_NPU_SOCKET_PORT_RANGE=auto MAX_JOBS=2 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
test -f "$MALLM_DSV41_PACK_LIB"
role=$1; shift
case "$role" in
  p|d|rs)
    exec bash "/plan/start_${role}.sh" "$@"
    ;;
  stack_check)
    export VLLM_PLUGINS=ascend_vllm,modelarts_ascend_kv_connector,ascend_model_loader,ascend_service_profiling,ascend_model,modelarts_general_plugin_patch
    export VLLM_ASCEND_ATTN_EPILOGUE=0 OMP_NUM_THREADS=1 ASCEND_RT_VISIBLE_DEVICES=1
    for mode in native dg_w4 zipflow zipahead; do
      if [[ "$mode" == dg_w4 ]]; then export PYTHONPATH="/mallm/experimental/dsv41_w2a8/deepgemm:$PYTHONPATH";fi
      MALLM_DSV41_ROUTED="$mode" python3 - <<'PY'
import os
import torch,torch_npu
import ascend_vllm as a
a.register()
a.register_general_plugin_patch()
from vllm_ascend.quantization.methods.w4a8.w4a8_mxfp4 import AscendW4A8MXFPDSDynamicFusedMoEMethod as DS
mode=os.environ['MALLM_DSV41_ROUTED']
if mode=='native':
    assert DS.apply._dsv41_observer
else:
    import deep_gemm as dg
    assert dg._C._dsv41_mxfp2==1 and dg._C.__file__.startswith('/mallm/')
    assert DS._mallm_dsv41_mode==mode
print("PASS registration",mode,flush=True)
PY
    done
    ;;
  link_check|layer_check)
    cd /mallm/experimental/dsv41_w2a8
    export OMP_NUM_THREADS=1 PYTHONPATH="$PWD/deepgemm:$PYTHONPATH" DG_JIT_CACHE_DIR=/work/dg-jit
    exec python3 -m torch.distributed.run --standalone --nproc-per-node=8 "tests/$role.py" "$@"
    ;;
  *) exit 2;;
esac
