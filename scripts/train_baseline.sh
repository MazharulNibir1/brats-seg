#!/usr/bin/env bash
# Train the student without a teacher. Run again to resume. Options: --pilot, --debug.
exec "$(dirname "$0")/run_detached.sh" baseline train --arm baseline "$@"
