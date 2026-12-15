#!/usr/bin/env bash
# Usage: run_detached.sh LOG_NAME COMMAND...   Runs a brats_seg command that survives a closed tab.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${OUT_ROOT:?set OUT_ROOT to the output folder}"
export PYTHONPATH="src:${DEPS:-$HOME/inspect-deps}"
# Return freed volumes to the system at once, so that memory use does not creep up over hours.
export MALLOC_MMAP_THRESHOLD_=1048576
log="$OUT_ROOT/logs/$1.log"
shift
mkdir -p "$OUT_ROOT/logs"
echo "== $(date) $*" >>"$log"
nohup python -u -m brats_seg.cli "$@" >>"$log" 2>&1 </dev/null &
echo "started as process $!"
echo "progress: tail -f $log"
