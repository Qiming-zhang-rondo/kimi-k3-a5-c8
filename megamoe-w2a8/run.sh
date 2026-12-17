#!/usr/bin/env bash
# Build and validate this checkout in place. No pip install or network access.
set -euo pipefail
cd "$(dirname "$0")"
root="$PWD"
export PYTHONPATH="$root/deepgemm${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
py="${PYTHON:-python3}"
py="$("$py" -c 'import sys; print(sys.executable)')"
task="${1:-smoke}"
if (( $# )); then shift; fi
if [[ -f regular_trace.json && ! "$task" =~ ^(cycles|localcycles|build|compile|cpu)$ ]]; then
    echo 'Diagnostic tree. Run cycles or localcycles here and use a clean build for layer timing.' >&2
    exit 2
fi
case "$task" in
  int2_5120) exec "$py" tests/int2_5120.py "$@" ;;
  compile) exec bash tests/compile_probe.sh "$root/deepgemm" "$root/.run/offline" ;;
  cpu) export TORCH_DEVICE_BACKEND_AUTOLOAD=0 OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"; exec "$py" -m unittest discover -s tests -v "$@" ;;
  cycles|localcycles)
    [[ -f regular_trace.json ]] || { echo 'Run tests/regular_trace_build.py to create a separate diagnostic tree first.' >&2; exit 2; }
    ;;
  prepare|aiv|aivprof|build|hccl|smoke|regular|regularprep|localmoe|sixlocal|sixep8|ziplocal|zipep8|zipcodes|hadlocal|hadep8|prefill1|prefill8|precision|perf|tune|cube|comm|vector|speed|decode5120|check5120|phases) ;;
  *) echo 'Usage: bash run.sh [cpu|compile|prepare|aiv|aivprof|build|hccl|smoke|regular|regularprep|localmoe|sixlocal|sixep8|ziplocal|zipep8|zipcodes|hadlocal|hadep8|prefill1|prefill8|localcycles|cycles|precision|perf|tune|cube|comm|vector|speed|decode5120|check5120|phases|int2_5120] [test flags]' >&2; exit 2 ;;
esac

export ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/ascend-toolkit/latest}}"
for file in bin/bisheng bin/ld.lld aarch64-linux/asc/include/adv_api; do
    if [[ ! -e "$ASCEND_HOME_PATH/$file" ]]; then
        echo "Missing $ASCEND_HOME_PATH/$file. Source the CANN toolkit environment first." >&2
        exit 1
    fi
done
# GCC 12 may be the native compiler, without C++20 <format>. Use the
# bundled AArch64 toolchain only if no compiler was explicitly selected.
hcc="$ASCEND_HOME_PATH/tools/hcc"
target=aarch64-target-linux-gnu
if [[ -z "${CXX:-}" && -z "${CC:-}" && "$(uname -m)" == aarch64 &&
      -x "$hcc/bin/$target-g++" && -x "$hcc/bin/$target-gcc" ]] &&
   ! printf '#include <format>\n' | c++ -std=c++20 -x c++ -E - >/dev/null 2>&1; then
    export CXX="$hcc/bin/$target-g++" CC="$hcc/bin/$target-gcc"
    # Do not prepend HCC's lib64. Its libstdc++ may lack the GLIBCXX_3.4.30
    # condition_variable::wait export required by GE custom tiling plugins.
    echo "Using CANN host compiler $CXX"
fi
export DG_SKIP_BUILD=0 DG_USE_LOCAL_VERSION=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
mkdir -p .run results
# Include the full source closure and compiler/runtime versions in the cache key.
W2_SOURCE_ID="$(TORCH_DEVICE_BACKEND_AUTOLOAD=0 "$py" - <<'PY' | tail -n 1
import hashlib, os, subprocess, sys
from pathlib import Path
from importlib.metadata import version
import torch
h = hashlib.sha256()
sdk = Path(os.environ['ASCEND_HOME_PATH']).resolve()
h.update(str((sdk, (sdk / 'include/aclnnop/aclnn_gemm_syrk.h').is_file())).encode())
for path in sorted(Path('deepgemm').rglob('*')):
    if path.suffix in ('.hpp', '.h', '.cpp', '.py') and 'build' not in path.parts and 'stubs' not in path.parts:
        h.update(str(path).encode())
        h.update(path.read_bytes())
h.update(str((sys.version, torch.__version__, version('torch-npu'), torch.compiled_with_cxx11_abi(),
              os.environ['ASCEND_HOME_PATH'])).encode())
for cc in [os.environ.get('CXX', 'c++'), os.environ['ASCEND_HOME_PATH']+'/bin/bisheng']:
    h.update(subprocess.check_output([cc, '--version']))
print(h.hexdigest())
PY
)"
[[ "$W2_SOURCE_ID" =~ ^[[:xdigit:]]{64}$ ]] || { echo 'Could not identify the build' >&2; exit 1; }
export W2_SOURCE_ID
export DG_JIT_CACHE_DIR="$root/.run/jit-$W2_SOURCE_ID"
mkdir -p "$DG_JIT_CACHE_DIR"
if [[ "$task" == build || ! -f .run/source-id || "$(cat .run/source-id)" != "$W2_SOURCE_ID" ]] ||
   ! compgen -G 'deepgemm/deep_gemm/_C*.so' > /dev/null; then
    (cd deepgemm && TORCH_DEVICE_BACKEND_AUTOLOAD=0 "$py" setup.py build_ext --inplace --force)
    printf '%s\n' "$W2_SOURCE_ID" > .run/source-id
fi
export W2_REVISION="$(git rev-parse HEAD 2>/dev/null || echo archive)"
if [[ "$W2_REVISION" == archive && -f .source-revision ]]; then
    rev="$(cat .source-revision)"
    [[ "$rev" =~ ^[a-f0-9]{40}$ ]] && export W2_REVISION="$rev"
fi
if [[ "$task" == build ]]; then
    echo "Host extension built. JIT compilation takes place on the first EP8 call."
    exit 0
fi
if [[ "$task" == aivprof ]]; then
    umask 077
    out="results/aivprof-$(date +%Y%m%d-%H%M%S)-$$"
    mkdir "$out"
    msprof op --aic-metrics=PipeUtilization,MemoryUB,Memory,ResourceConflictRatio,L2Cache \
        --output="$out" --launch-count=1 "$py" tests/aiv_probe.py --profile "$@"
    counter_args=()
    for arg in "$@"; do
        case "${arg#--stages=}" in
            dual_credits|dual_l0|dual_small|half72|half80|half88|half88_credits) counter_args=(--dual) ;;
        esac
    done
    "$py" tests/aiv_counters.py "$out" --output "$out/summary.json" "${counter_args[@]}"
    echo "Local profiles in $out. Share only the reviewed summary.json."
    exit 0
fi
if [[ "$task" == prepare ]]; then
    exec "$py" tests/prepare_probe.py "$@"
fi
if [[ "$task" == regularprep ]]; then
    exec "$py" tests/regular_prepare_probe.py "$@"
fi
if [[ "$task" == localcycles ]]; then
    exec "$py" tests/regular_local.py --cycles --repeats 1 --variants w4 zip4 zipi zipflow "$@"
fi
if [[ "$task" == localmoe ]]; then
    exec "$py" tests/regular_local.py "$@"
fi
if [[ "$task" == prefill1 ]]; then
    exec "$py" tests/regular_prefill.py "$@"
fi
if [[ "$task" == zipcodes ]]; then
    exec "$py" tests/zip_codebooks.py "$@"
fi
if [[ "$task" == ziplocal ]]; then
    exec "$py" tests/zip_six.py "$@"
fi
if [[ "$task" == hadlocal ]]; then
    exec "$py" tests/zip_hadamard.py "$@"
fi
if [[ "$task" == sixlocal ]]; then
    exec "$py" tests/six_decode.py "$@"
fi
if [[ "$task" == aiv ]]; then
    exec "$py" tests/aiv_probe.py "$@"
fi
# Configure the device NIC before the first torch_npu import. All torchrun
# workers inherit one policy. Preserve an explicit site-assigned port range.
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-auto}"
echo "HCCL_NPU_SOCKET_PORT_RANGE=$HCCL_NPU_SOCKET_PORT_RANGE"
"$py" - <<'PY'
import torch, torch_npu
from pathlib import Path
import deep_gemm as dg
if Path(dg._C.__file__).resolve().parent != Path('deepgemm/deep_gemm').resolve():
    raise ImportError(f"Unexpected deep_gemm extension: {dg._C.__file__}")
if torch.npu.device_count() < 8:
    raise RuntimeError("This test requires 8 allocated visible NPUs on one EP8 host")
print('EP8', torch.npu.get_device_name(0), dg._C.__file__, flush=True)
PY
if [[ "$task" == cycles ]]; then
    exec "$py" -m torch.distributed.run --standalone --nproc-per-node=8 tests/regular_cycles.py "$@"
fi
if [[ "$task" == regular ]]; then
    exec "$py" -m torch.distributed.run --standalone --nproc-per-node=8 tests/ep8_regular.py "$@"
fi
if [[ "$task" == prefill8 ]]; then
    exec "$py" -m torch.distributed.run --standalone --nproc-per-node=8 tests/regular_prefill.py --ep8 "$@"
fi
if [[ "$task" == zipep8 ]]; then
    exec "$py" -m torch.distributed.run --standalone --nproc-per-node=8 tests/zip_six.py --ep8 "$@"
fi
if [[ "$task" == hadep8 ]]; then
    exec "$py" -m torch.distributed.run --standalone --nproc-per-node=8 tests/zip_hadamard.py --ep8 "$@"
fi
if [[ "$task" == sixep8 ]]; then
    exec "$py" -m torch.distributed.run --standalone --nproc-per-node=8 tests/six_decode.py --ep8 "$@"
fi
if [[ "$task" == hccl ]]; then
    # One fresh communicator per invocation. Keep raw logs local to the host.
    umask 077
    out="results/hccl-$(date +%Y%m%d-%H%M%S)-$$"
    mkdir "$out"
    export DG_HCCL_TRACE=1 ASCEND_SLOG_PRINT_TO_STDOUT=1 ASCEND_GLOBAL_LOG_LEVEL=1
    echo "revision=$W2_REVISION source=$W2_SOURCE_ID"
    echo "Local logs in $out. Share only the reviewed summary.json."
    rc=0
    timeout --kill-after=30s "${DG_HCCL_TIMEOUT:-180s}" "$py" -m torch.distributed.run \
        --standalone --nproc-per-node=8 tests/hccl_init.py "$@" --output-dir "$out" \
        >"$out/console.log" 2>&1 || rc=$?
    "$py" tests/hccl_summary.py "$out" --exit-code "$rc"
    exit "$rc"
fi
case "$task" in
  smoke) args=(--task precision --variants auto --sizes 1 64 65 129 --patterns uniform) ;;
  precision) args=(--task precision --variants auto --sizes 1 2 3 4 8 32 63 64 65 128 129 256 --patterns uniform hot sparse zero --seeds 127 542) ;;
  tune) args=(--task perf --sizes 8 32 64 65 129 256 --patterns uniform --seeds 127 542 --modes fused stream --variants lut pair ahead stripe --repeats 8 --samples 15 --share) ;;
  cube) args=(--task perf --sizes 8 32 64 65 128 129 256 --patterns uniform --seeds 127 542 --modes fused stream --variants ahead overlap double compact scales combo peer --repeats 8 --samples 15 --share) ;;
  comm) args=(--task perf --compare-w4 --sizes 8 32 64 65 128 129 256 --patterns uniform --seeds 127 542 --modes fused stream --variants combo peer fix dispatch reduce send early comm --repeats 8 --samples 15 --share) ;;
  vector) args=(--task perf --compare-w4 --sizes 8 32 64 65 128 129 256 --patterns uniform --seeds 127 542 --modes fused --variants unroll2 unroll4 bits fifo pipe arith --repeats 8 --samples 15 --share) ;;
  check5120) args=(--task precision --hidden-size 5120 --compare-w4 --variants auto --sizes 1 2 3 4 8 10 11 16 17 32 48 63 64 65 128 129 256 257 512 513 1024 --patterns uniform hot sparse zero zero_hot mixed --seeds 983 --modes fused stream --share) ;;
  decode5120) args=(--task perf --hidden-size 5120 --compare-w4 --variants auto --sizes 1 2 3 4 8 12 16 24 32 48 63 64 65 --patterns uniform --seeds 127 542 983 --modes fused stream --samples 31 --repeats 8 --share) ;;
  speed) args=(--task perf --compare-w4 --sizes 1 8 32 64 65 128 129 256 384 512 768 1024 --patterns uniform --seeds 127 542 --modes fused stream --variants auto --repeats 8 --samples 31 --share) ;;
  phases) args=(--task phases --sizes 8 32 256 --patterns uniform --seeds 127 --modes serial stream fused --variants auto --repeats 4 --samples 15 --share) ;;
  perf) args=(--task perf --variants auto --sizes 1 8 32 64 65 128 129 256 --patterns uniform --seeds 127 542 --repeats 8 --samples 31) ;;
esac
out="results/$task-$(date +%Y%m%d-%H%M%S)-$$.json"
echo "revision=$W2_REVISION source=$W2_SOURCE_ID"
exec "$py" -m torch.distributed.run --standalone --nproc-per-node=8 tests/ep8_decode.py \
    "${args[@]}" --output "$out" "$@"
