#!/usr/bin/env bash
# Run once on an allocated, idle EP8 node in a CANN environment.
# On a shared host: bash tests/with_idle_ep8.sh bash tests/regular_bound_ep8.sh
set -euo pipefail
cd "$(dirname "$0")/.."
root=$PWD
py=${PYTHON:-python3}
if [[ -e regular_trace.json || -e regular_schedule.json ]]; then
    echo 'Start from the clean component, without tracing or a schedule trial.' >&2
    exit 2
fi
case "${1:-}" in
    '') modes=(default zip4 zipi zipflow) ;;
    --schedules) modes=(default zip4 zipi zipflow stable2 front2) ;;
    --reverse) modes=(front2 stable2 zipflow zipi zip4 default) ;;
    --cycles) modes=(window edges fc2) ;;
    *) echo 'Usage: bash tests/regular_bound_ep8.sh [--schedules|--reverse|--cycles]' >&2; exit 2 ;;
esac
mkdir -p results
out=$(mktemp -d "$root/results/regular-bound-XXXXXXXX")
echo "Output: $out"
if [[ -n ${1:-} ]]; then
    work=$(mktemp -d)
    work=$(cd "$work" && pwd -P)
    if [[ "$work/" == "$(pwd -P)/"* ]]; then
        rmdir "$work"
        work=$(mktemp -d /tmp/regular-trial-XXXXXXXX)
    fi
    echo "Isolated builds: $work"
fi
root_built=0
for mode in "${modes[@]}"; do
    if [[ ${1:-} == --cycles ]]; then
        src="$work/$mode"
        "$py" tests/regular_trace_build.py "$src" --mode "$mode"
        bash "$src/run.sh" build
        for variant in twice4 zip4 zipi zipflow; do
            echo "Tracing $mode $variant"
            prefix="$out/$mode-$variant"
            timeout --kill-after=20s 900s bash "$src/run.sh" cycles --w2-variant "$variant" \
                --sizes 2 4 8 --seeds 1423 6301 9613 --samples 9 --share --output "$prefix.json"
            "$py" tests/regular_report.py "$prefix.share.json.gz" --sizes 2 4 8 > "$prefix.summary.json"
            "$py" -c 'import json, sys
d = json.load(open(sys.argv[1]))
if d["mode"] != sys.argv[2] or d["w2"] != sys.argv[3]:
    raise SystemExit("Unexpected cycle capture")
print(json.dumps(d["overall"], indent=2))' "$prefix.summary.json" "$mode" "$variant"
        done
        continue
    fi
    src=$root
    variant=twice4
    schedule=default
    if [[ $mode == zip* ]]; then
        variant=$mode
    elif [[ $mode != default ]]; then
        schedule=$mode
        src="$work/$mode"
        "$py" tests/regular_schedule_trial.py "$src" --mode "$mode"
    fi
    echo "Testing $mode"
    flags=(regular --w2-variant "$variant" --share)
    if [[ "$src" != "$root" ]] || (( ! root_built )); then
        bash "$src/run.sh" build
        if [[ "$src" == "$root" ]]; then root_built=1; fi
    fi
    timeout --kill-after=20s 600s bash "$src/run.sh" "${flags[@]}" \
        --task precision --prepare fused --sizes 1 2 3 4 5 6 7 8 \
        --patterns uniform hot sparse zero --seeds 7717 --output "$out/$mode-check.json"
    timeout --kill-after=20s 900s bash "$src/run.sh" "${flags[@]}" \
        --task perf --prepare compare --sizes 2 4 8 1 3 5 6 7 \
        --patterns uniform --seeds 1423 2371 6301 7771 9613 --samples 36 --repeats 7 \
        --output "$out/$mode.json"
    "$py" tests/regular_report.py "$out/$mode.share.json.gz" --sizes 2 3 4 5 6 7 8 \
        > "$out/$mode.summary.json"
    "$py" -c 'import json, sys
d = json.load(open(sys.argv[1]))
if (d["schedule"] != sys.argv[2] or d["w2"] != sys.argv[3] or d["overall"]["cases"] != 35
        or d["overall"]["fused_vs_separate"]["w2"]["P50"]["cases"] != 35):
    raise SystemExit("Unexpected variant or incomplete report")
print(json.dumps(d["overall"], indent=2))' "$out/$mode.summary.json" "$schedule" "$variant"
done
echo "Review $out/*.summary.json and $out/*.share.json.gz"
