#!/usr/bin/env bash
# Run from the repository root. Keep the lock across all child processes.
set -euo pipefail
: "${TT_METAL_RUNTIME_ROOT:?Set the matching Metalium runtime root}"
: "${TT_VISIBLE_DEVICES:?Select the PCIe devices to lock}"
export PYTHONPATH="$PWD/build:${TT_LOCK_ROOT:-$HOME/tt-lock}:${PYTHONPATH:-}"
export TT_METAL_CACHE="${TT_METAL_CACHE:-$PWD/build/jit}"
python="${PYTHON:-python3}"
case "${1:-}" in
    wh) cols=1; export TT_METAL_SLOW_DISPATCH_MODE=1 ;;
    bh) cols=2; unset TT_METAL_SLOW_DISPATCH_MODE ;;
    *) echo "usage: $0 wh|bh [source_rank|test] [page_bytes]" >&2; exit 2 ;;
esac
if [[ ${2:-} == test ]]; then
    exec "$python" -u -m tt_lock timeout 120 "${BUILD_DIR:-build}/channel_test" "$cols"
fi
exec "$python" -u -m tt_lock timeout 360 "${BUILD_DIR:-build}/p2p_bench" "${3:-32768}" 5 "${2:-0}" "$cols"
