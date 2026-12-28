#!/usr/bin/env bash
# Single-command verification gate for agent-admissibility (board + context/harness doctor + pytest).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
cd "$ROOT"

export PYTHONDONTWRITEBYTECODE=1
if [ -z "${TAU2_DATA_DIR:-}" ] && [ -d "$ROOT/.upstream_cache/tau2-bench/data" ]; then
  export TAU2_DATA_DIR="$ROOT/.upstream_cache/tau2-bench/data"
fi

echo "[1/3] Checking blackboard invariants..."
python3 scripts/board.py --check

echo "[2/3] Running context & harness doctor..."
python3 scripts/doctor.py

echo "[3/3] Running harness unit & statistical tests..."
PYTEST_ARGS=(-q -p no:cacheprovider --capture=sys)
# Legacy Wave 1-4 synthetic benchmark suites were removed in commit 8314ee0 for S05+
if [ ! -d "$ROOT/benchmarks/tau2_shift" ]; then
  PYTEST_ARGS+=(
    --ignore=tests/test_benchmarks.py
    --ignore=tests/test_wave2_benchmarks.py
    --ignore=tests/test_wave3_benchmarks.py
    --ignore=tests/test_wave4_benchmarks.py
    -k "not test_wave3_dev_splits_and_builtin_foils_closed_loop"
  )
fi

if [ -x "$ROOT/.venv_s05/bin/python" ]; then
  PYTHONPATH=. "$ROOT/.venv_s05/bin/python" -m pytest "${PYTEST_ARGS[@]}" tests/
elif command -v uv >/dev/null 2>&1; then
  PYTHONPATH=. uv run --with pytest pytest "${PYTEST_ARGS[@]}" tests/
else
  PYTHONPATH=. python3 -m pytest "${PYTEST_ARGS[@]}" tests/
fi

echo "ALL CHECKS PASSED."
