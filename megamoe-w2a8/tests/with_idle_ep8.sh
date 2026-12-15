#!/usr/bin/env bash
# Run on the Linux host, outside docker. All clients must share the same inode.
set -euo pipefail
if (( $# < 1 )); then
    echo 'Usage: bash tests/with_idle_ep8.sh COMMAND [ARG ...]' >&2
    exit 2
fi
lock=${NPU_EP8_LOCK:-/tmp/npu241.lock}
if [[ ! -e "$lock" && ! -L "$lock" ]]; then
    (umask 022; set -C; : > "$lock") 2>/dev/null || true
fi
if [[ ! -f "$lock" || -L "$lock" || $(stat -c %h "$lock") != 1 ]]; then
    echo 'Expected a regular shared lock file' >&2
    exit 1
fi
exec 9<"$lock"
flock -xn 9 || { echo "Another job holds $lock" >&2; exit 75; }
check_idle() {
    local snapshot
    snapshot="$(npu-smi info)" || return 1
    [[ $(grep -c 'No running processes found in NPU' <<<"$snapshot" || true) == 8 ]]
}
if ! check_idle || ! sleep 2 || ! check_idle; then
    echo 'Expected eight idle NPUs on this host, skipping' >&2
    exit 75
fi
# Keep the descriptor in this shell until the foreground command exits.
"$@" 9<&-
