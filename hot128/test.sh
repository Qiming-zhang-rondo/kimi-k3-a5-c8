#!/usr/bin/env bash
# CPU-only checkout checks. No access to a live VA process or NPU.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
unset SFA_HOT128_FIT_DECODE_RING SFA_HOT128_DIRECT_CHUNK SFA_SHARED_P SFA_COMPACT_EXCHANGE SFA_HOT128_PREFILL_FAST
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
repo=$(cd .. && pwd)
python3 -B stage.py D "$tmp/D"
python3 -B stage.py P "$tmp/P"
python3 -B ring128/build_src.py "$repo" "$tmp/src" "$repo"
cmp base-inputs.json "$tmp/src/inputs.json"
python3 -B ring128/p_fast/device.py "$tmp/src"
bash -n ring128/build.sh
bash -n "$tmp/src/queue.sh"
c++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined ring128/p_fast/test_tiles.cpp -o "$tmp/tiles"
"$tmp/tiles"
bash direct/check_cpp.sh "$tmp/src/experimental/single_pass"
bash ring128/host.sh "$tmp/P"
mkdir -p "$tmp/P/mx-stage/mx"
cp -R "$tmp/P/framework_integration/sfa_recent128" "$tmp/P/mx-stage/mx/"
python3 -B ring128/test_hint.py --root "$tmp/P"
python3 -B ring128/test_paths.py "$tmp/P" --cpu
python3 -B ring128/p_fast/test_fast.py "$tmp/P"
python3 -B ring128/p_fast/bench.py "$tmp/P" --inputs-only
python3 -B results/summarize.py
for role in P D; do
  mkdir -p "$tmp/$role/tests"
  cp "$repo/tests/test_pd_arena.py" "$tmp/$role/tests/"
  (
    cd "$tmp/$role/framework_integration"
    export PYTHONPATH="$tmp/$role${PYTHONPATH:+:$PYTHONPATH}"
    for suite in native prefix pd serving mxllm; do
      echo "$role / $suite"
      python3 -B -m unittest discover -s tests -p "test_${suite}_*.py" -q
    done
  )
done
echo 'PASS CPU checks. A5 execution is separate.'
