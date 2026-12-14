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
case "$task" in
  cpu) exec "$py" -m unittest discover -s tests -v "$@" ;;
  build|smoke|precision|perf) ;;
  *) echo 'Usage: bash run.sh [cpu|build|smoke|precision|perf] [test flags]' >&2; exit 2 ;;
esac

export ASCEND_HOME_PATH="${ASCEND_HOME_PATH:-${ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/ascend-toolkit/latest}}"
for file in bin/bisheng bin/ld.lld aarch64-linux/asc/include/adv_api; do
    if [[ ! -e "$ASCEND_HOME_PATH/$file" ]]; then
        echo "Missing $ASCEND_HOME_PATH/$file. Source the CANN 9.3 toolkit environment first." >&2
        exit 1
    fi
done
export DG_SKIP_BUILD=0 DG_USE_LOCAL_VERSION=0
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
mkdir -p .run results
# Include the full source closure and compiler/runtime versions in the cache key.
W2_SOURCE_ID="$("$py" - <<'PY' | tail -n 1
import hashlib, os, subprocess, sys
from pathlib import Path
import torch, torch_npu
h = hashlib.sha256()
for path in sorted(Path('deepgemm').rglob('*')):
    if path.suffix in ('.hpp', '.h', '.cpp', '.py') and 'build' not in path.parts and 'stubs' not in path.parts:
        h.update(str(path).encode())
        h.update(path.read_bytes())
h.update(str((sys.version, torch.__version__, torch_npu.__version__, torch.compiled_with_cxx11_abi(),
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
    (cd deepgemm && "$py" setup.py build_ext --inplace --force)
    printf '%s\n' "$W2_SOURCE_ID" > .run/source-id
fi
export W2_REVISION="$(git rev-parse HEAD 2>/dev/null || echo archive)"
if [[ "$task" == build ]]; then
    echo "Host extension built. JIT compilation takes place on the first EP8 call."
    exit 0
fi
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
case "$task" in
  smoke) args=(--task precision --sizes 1 64 65 129 --patterns uniform) ;;
  precision) args=(--task precision --sizes 1 2 3 4 8 32 63 64 65 128 129 256 --patterns uniform hot sparse zero --seeds 127 542) ;;
  perf) args=(--task perf --sizes 1 8 32 64 65 128 129 256 --patterns uniform --seeds 127 542 --repeats 8 --samples 31) ;;
esac
out="results/$task-$(date +%Y%m%d-%H%M%S)-$$.json"
echo "revision=$W2_REVISION source=$W2_SOURCE_ID"
exec "$py" -m torch.distributed.run --standalone --nproc-per-node=8 tests/ep8_decode.py \
    "${args[@]}" --output "$out" "$@"
