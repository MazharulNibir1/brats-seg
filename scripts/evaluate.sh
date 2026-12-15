#!/usr/bin/env bash
# The one test-set evaluation: the teacher and every finished student, surviving a closed tab.
# Run it again after a stop: scored cases are kept. Refuses to start beside a training run.
exec "$(dirname "$0")/run_detached.sh" final evaluate --final "$@"
