#!/usr/bin/env bash
# Train the student with the frozen teacher. Run again to resume. Options: --pilot, --debug.
exec "$(dirname "$0")/run_detached.sh" distill train --arm distill "$@"
