#!/usr/bin/env bash
# Run from the repository root. Keep the lock across all child processes.
set -euo pipefail
: "${TT_METAL_RUNTIME_ROOT:?Set the matching Metalium runtime root}"
: "${TT_VISIBLE_DEVICES:?Select the PCIe devices to lock}"
export PYTHONPATH="$PWD/build:${TT_LOCK_ROOT:-$HOME/tt-lock}:${PYTHONPATH:-}"
export TT_METAL_CACHE="${TT_METAL_CACHE:-$PWD/build/jit}"
python="${PYTHON:-python3}"
case "${1:-}" in
    wh) cols=1 ;;
    bh) cols=2 ;;
    *) echo "usage: $0 wh|bh [txccl|reverse|moreh|both] [page_bytes]" >&2; exit 2 ;;
esac
mode=${2:-txccl}
page=${3:-4096}
[[ $mode == reverse || $mode == txccl || $mode == moreh || $mode == both ]] || exit 2
[[ $page == 4096 || $page == 32768 ]] || exit 2
exec "$python" -u -m tt_lock timeout 300 bash -ec '
    if [[ $1 == reverse ]]; then
        exec build/p2p_bench "$2" 5 1 "$3"
    fi
    if [[ $1 != moreh ]]; then
        build/p2p_bench "$2" 5 0 "$3"
    fi
    if [[ $1 != txccl ]]; then
        # The two-chip SDK cannot wrap its config ring on a source-only
        # workload (MAF-21425). Use a fresh queue for each size.
        for size in 1 16 256; do
            "$4" bench/reference.py "$5" "$2" 5 "$size"
        done
    fi
' bench "$mode" "$page" "$cols" "$python" "$1"
