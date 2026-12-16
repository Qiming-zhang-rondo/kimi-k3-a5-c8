#!/usr/bin/env bash
# Run in a CANN environment with exclusive access to a single EP8 node.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
out=$(mktemp -d results/regular-XXXXXXXX)
echo "Results in $out"
bash run.sh regular --task precision --w2-variant twice4 --sizes 1 2 4 8 65 128 \
    --seeds 7717 --patterns hot sparse zero --share --output "$out/check.json"
for v in paired twice4; do
    bash run.sh regular --task perf --w2-variant "$v" --sizes 2 4 8 1 3 5 6 7 \
        --seeds 1423 2371 6301 7771 9613 --samples 36 --repeats 7 --share --output "$out/$v.json"
    "${PYTHON:-python3}" tests/regular_report.py "$out/$v.share.json.gz" --sizes 2 3 4 5 6 7 8 \
        | tee "$out/$v.summary.json"
done
echo "Checked precision and both D runs. See $out"
