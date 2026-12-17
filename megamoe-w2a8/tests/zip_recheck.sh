#!/usr/bin/env bash
# Run inside the allocated CANN environment. Reserve idle hardware on the
# host first. For EP1, expose a single idle device as logical device zero.
set -euo pipefail
cd "$(dirname "$0")/.."
mode=${1:-ep1}
out=${2:-"results/zip-recheck-$(date +%Y%m%d-%H%M%S)"}
mkdir -p "$out"
common=(--sizes 1 2 4 8 --patterns uniform hot mixed --seeds 9013 1423 --samples 28 --repeats 5)
report() {
    "${PYTHON:-python3}" tests/zip_report.py "$out/$1.json" --output "$out/$1-compact.json"
}
case "$mode" in
    ep1)
        bash run.sh ziplocal "${common[@]}" --variants zipbits zipahead zipa8 zipnative --compare-six \
            --output "$out/layer.json"
        report layer
        bash run.sh zipcodes --overlap --sizes 1 2 4 8 9 16 --patterns uniform hot mixed \
            --seeds 9013 1423 --samples 28 --repeats 5 --output "$out/codebooks.json"
        report codebooks
        bash run.sh aiv --decoders zipi mx_native4 int_native4 mx_bits4 int_bits4 \
            --stages decode decode_write credits --short 72 --long 180 --samples 36 --banks 4 \
            --repeats 5 --output "$out/aiv.json"
        ;;
    ep8)
        bash run.sh zipep8 "${common[@]}" --compare-six --variants zipbits zipahead zipa8 zipnative \
            --output "$out/ep8.json"
        report ep8
        bash run.sh zipep8 --eager-only --variants zipbits zipahead zipa8 --sizes 1 4 8 \
            --patterns zero sparse hot mixed --seeds 9013 1423 --output "$out/ep8-stress.json"
        ;;
    trace)
        # Only valid in a separate instrumented tree created by regular_trace_build.py.
        bash run.sh localcycles --variants w4 zipflow zipbits zipahead zipa8 \
            --sizes 2 4 8 --patterns uniform hot --seeds 9013 1423 --samples 8 --output "$out/trace.json"
        "${PYTHON:-python3}" tests/zip_report.py "$out/trace.json"
        ;;
    *) echo 'usage: bash tests/zip_recheck.sh ep1|ep8|trace [output-directory]' >&2; exit 2 ;;
esac
