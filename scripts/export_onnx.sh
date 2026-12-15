#!/usr/bin/env bash
# Usage: scripts/export_onnx.sh BEST_CKPT   Runs on the Mac. Writes web/models/student_fp16.onnx,
# student_fp32.onnx and student.json, after checking both files against PyTorch.
set -euo pipefail
checkpoint="$(realpath "${1:?give the best.ckpt to export}")"
cd "$(dirname "$0")/.."
exec python -m brats_seg.cli export --checkpoint "$checkpoint"
