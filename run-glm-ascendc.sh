#!/usr/bin/env bash
# Isolated build and test. No SSH, installers, service changes or device resets.
set -euo pipefail
umask 077
repo="$(cd "$(dirname "$0")" && pwd)"
cd "$repo"
python="${PYTHON:-python3}"
export PYTHONDONTWRITEBYTECODE=1
if [[ "${1:-}" == "--help" ]]; then
    printf '%s\n' 'Usage: bash run-glm-ascendc.sh LOGICAL_ID PHYSICAL_ID [--timing graph] [--splits 4,2] [--hits uniform,128,0]'
    exit 0
fi
if [[ $# -lt 2 || ! "$1" =~ ^[0-9]+$ || ! "$2" =~ ^[0-9]+$ ]]; then
    echo "Supply the allocated logical card and physical npu-smi ID. See --help." >&2
    exit 2
fi
logical="$1"
physical="$2"
shift 2
for arg in "$@"; do
    case "$arg" in
        --device*|--physical-id*|--output*|--lib*) echo "Device and private paths are set by the launcher" >&2; exit 2 ;;
    esac
done
"$python" - "$physical" <<'PY'
import subprocess, sys
sys.path.insert(0, "kv-native-twopass/hotkv")
from glm_device import idle_device
print(idle_device(subprocess.check_output(["npu-smi","info"], text=True, timeout=20), int(sys.argv[1])))
PY
: "${ASCEND_HOME_PATH:?Use the existing matching A5 CANN environment}"
out="$(mktemp -d "${TMPDIR:-/tmp}/glm-ascendc.XXXXXXXX")"
echo "Output $out"
export ASCEND_CACHE_PATH="$out/build-cache" TASK_QUEUE_ENABLE=0
mkdir "$ASCEND_CACHE_PATH"
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    git rev-parse HEAD > "$out/source-commit"
    git status --porcelain -- experimental/single_pass native_c4_source deps kv-native-twopass/hotkv > "$out/source-status"
fi
cmake -S experimental/single_pass -B "$out/build" -DCMAKE_ASC_ARCHITECTURES=dav-3510 \
    -DSFA_SDK_ROOT="$ASCEND_HOME_PATH" -DCMAKE_BUILD_TYPE=Release \
    -DGLM_FP8_LOAD_ROWS="${GLM_FP8_LOAD_ROWS:-32}" -DGLM_FP8_MASKED="${GLM_FP8_MASKED:-ON}" \
    2>&1 | tee "$out/configure.log"
cmake --build "$out/build" -j "${GLM_JOBS:-4}" 2>&1 | tee "$out/build.log"
"$python" kv-native-twopass/hotkv/glm_ascend_a5.py --device "npu:$logical" \
    --physical-id "$physical" --lib "$out/build/libglm_recent128.so" --output "$out/results" \
    "$@" 2>&1 | tee "$out/run.log"
