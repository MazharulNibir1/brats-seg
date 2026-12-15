#!/usr/bin/env bash
# Usage: train_students.sh   Trains the baseline, then the distilled student, surviving a closed tab.
# Run it again after a stop: a finished arm is skipped and an unfinished one resumes.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${OUT_ROOT:?set OUT_ROOT to the output folder}"
: "${DATA_ROOT:?set DATA_ROOT to the data folder}"
export PYTHONPATH="src:${DEPS:-$HOME/inspect-deps}"
export MALLOC_MMAP_THRESHOLD_=1048576  # as in run_detached.sh
mkdir -p "$OUT_ROOT/logs"
# The distilled run starts only if the baseline finished.
nohup bash -c 'for arm in baseline distill; do
    echo "== $(date) train --arm $arm" >>"$OUT_ROOT/logs/$arm.log"
    python -u -m brats_seg.cli train --arm "$arm" >>"$OUT_ROOT/logs/$arm.log" 2>&1 \
      || { echo "== $(date) $arm stopped with an error: see logs/$arm.log"; exit 1; }
  done
  echo "== $(date) both students finished"' >>"$OUT_ROOT/logs/students.log" 2>&1 </dev/null &
echo "started as process $!"
echo "progress: tail -f $OUT_ROOT/logs/baseline.log, then distill.log; summary: logs/students.log"
