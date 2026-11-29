#!/usr/bin/env bash
# Step 0 (CPU): every self-test of the code on synthetic data; the last line says RUN_SELFTESTS ALL PASSED or names
# the failed tests. Optional argument: a new folder for the test output.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
"${BASE_PYTHON:-/root/miniconda3/bin/python}" tests/run_selftests.py "$@"
