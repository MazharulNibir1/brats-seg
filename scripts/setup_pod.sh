#!/usr/bin/env bash
# Install what the pod's conda base lacks into a separate folder, then check every dependency.
# Safe to repeat: it installs nothing if the check already passes. No conda package is changed.
set -euo pipefail
cd "$(dirname "$0")/.."
deps="${DEPS:-$HOME/inspect-deps}"
export PYTHONPATH="src:$deps"

check() { python -m brats_seg.utils.environment requirements-pod.txt; }
base_versions() { python -c "import numpy, torch; print('numpy', numpy.__version__, numpy.__file__, '| torch', torch.__version__, torch.__file__)"; }

before="$(PYTHONPATH='' base_versions)"
if ! check; then
  # /tmp on the pod is a small RAM disk, so unpack under the home folder.
  TMPDIR="$(mktemp -d "$HOME/.setup-pod.XXXXXX")"
  export TMPDIR
  trap 'rm -rf "$TMPDIR"' EXIT
  python -m pip install --no-deps --no-cache-dir --upgrade --target "$deps" -r requirements-pod.txt
  echo "== checking again"
  check || { echo "MISSING PACKAGES: send the lines above" >&2; exit 1; }
fi
after="$(base_versions)"
if [ "$before" != "$after" ]; then
  echo "numpy or torch changed: $before -> $after" >&2
  exit 1
fi
echo "$after"
python -c "import brats_seg.engine.trainer, brats_seg.engine.final, tensorboard.main, torch; print('imports work; CUDA available:', torch.cuda.is_available())"
df -h "$HOME" | tail -1
