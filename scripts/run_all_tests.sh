#!/bin/sh
set -e
cd "$(dirname "$0")/.."
unset NOEMA_AUDIT_PATH
modules=$(ls tests/test_*.py | sed 's#tests/##; s#\.py$##' | tr '\n' ' ')
python -m tests.run_selected $modules
