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
    printf '%s\n' '       bash run-glm-ascendc.sh tp 0,1 --b-suite overlap --timing graph' \
        'TP requires two or four physical IDs in ASCEND_RT_VISIBLE_DEVICES order.' \
        'Without remapping only 0,1 or 0,1,2,3 is accepted.'
    exit 0
fi
if [[ $# -lt 2 ]]; then
    echo "Supply the allocated logical card and physical npu-smi ID. See --help." >&2
    exit 2
fi
logical="$1"
physical="$2"
shift 2
suite=""
need_suite=0
for arg in "$@"; do
    case "$arg" in
        --|--device*|--physical-id*|--tp-physical-ids*|--output*|--lib*)
            echo "Device and private paths are set by the launcher" >&2; exit 2 ;;
    esac
    if [[ "$need_suite" == 1 ]]; then
        suite="$arg"
        need_suite=0
    elif [[ "$arg" == --b-suite || "$arg" == --b-suite=* ]]; then
        if [[ -n "$suite" ]]; then
            echo "Supply --b-suite only once" >&2
            exit 2
        fi
        if [[ "$arg" == --b-suite ]]; then
            need_suite=1
        else
            suite="${arg#*=}"
        fi
    fi
done
runner=("$python")
if [[ "$logical" == tp ]]; then
    if [[ "$suite" != overlap || "$need_suite" != 0 ]]; then
        echo "TP requires --b-suite overlap" >&2
        exit 2
    fi
    if [[ ! "$physical" =~ ^(0|[1-9][0-9]*)(,(0|[1-9][0-9]*)){1,3}$ ]]; then
        echo "TP requires a comma-separated list of two or four physical IDs" >&2
        exit 2
    fi
    IFS=, read -r -a ids <<< "$physical"
    world="${#ids[@]}"
    if [[ "$world" != 2 && "$world" != 4 ]]; then
        echo "Only TP2 and TP4 are supported" >&2
        exit 2
    fi
    if [[ "${ASCEND_RT_VISIBLE_DEVICES+x}" == x ]]; then
        if [[ "$ASCEND_RT_VISIBLE_DEVICES" != "$physical" ]]; then
            echo "TP IDs must match ASCEND_RT_VISIBLE_DEVICES in rank order" >&2
            exit 2
        fi
    elif [[ "$physical" != 0,1 && "$physical" != 0,1,2,3 ]]; then
        echo "Set ASCEND_RT_VISIBLE_DEVICES to the exact TP list for remapped IDs" >&2
        exit 2
    fi
    runner+=(-m torch.distributed.run --standalone --nnodes=1 --nproc-per-node="$world")
    device_args=(--tp-physical-ids "$physical")
elif [[ "$logical" =~ ^[0-9]+$ && "$physical" =~ ^[0-9]+$ ]]; then
    device_args=(--device "npu:$logical" --physical-id "$physical")
else
    echo "Invalid device selection. See --help." >&2
    exit 2
fi
"$python" - "$physical" <<'PY'
import subprocess, sys
sys.path.insert(0, "kv-native-twopass/hotkv")
from glm_device import idle_device
ids = list(map(int, sys.argv[1].split(",")))
if len(set(ids)) != len(ids):
    sys.exit("TP physical IDs must be distinct")
info = subprocess.check_output(["npu-smi","info"], text=True, timeout=20)
for physical in ids:
    print(idle_device(info, physical))
PY
: "${ASCEND_HOME_PATH:?Use the existing matching A5 CANN environment}"
sdk="${ASCEND_HOME_PATH%/}"
sdk="${sdk%/aarch64-linux}"
out="$(mktemp -d "${TMPDIR:-/tmp}/glm-ascendc.XXXXXXXX")"
echo "Output $out"
export ASCEND_CACHE_PATH="$out/build-cache" TASK_QUEUE_ENABLE=0
mkdir "$ASCEND_CACHE_PATH"
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    git rev-parse HEAD > "$out/source-commit"
    git status --porcelain -- experimental/single_pass native_c4_source deps kv-native-twopass/hotkv > "$out/source-status"
fi
cmake -S experimental/single_pass -B "$out/build" -DCMAKE_ASC_ARCHITECTURES=dav-3510 \
    -DSFA_SDK_ROOT="$sdk" -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_MODULE_PATH="$sdk/aarch64-linux/tikcpp/ascendc_kernel_cmake/asc_modules" \
    -DGLM_FP8_LOAD_ROWS="${GLM_FP8_LOAD_ROWS:-32}" -DGLM_FP8_MASKED="${GLM_FP8_MASKED:-ON}" \
    2>&1 | tee "$out/configure.log"
cmake --build "$out/build" -j "${GLM_JOBS:-4}" 2>&1 | tee "$out/build.log"
"${runner[@]}" kv-native-twopass/hotkv/glm_ascend_a5.py "${device_args[@]}" \
    --lib "$out/build/libglm_recent128.so" --output "$out/results" \
    "$@" 2>&1 | tee "$out/run.log"
