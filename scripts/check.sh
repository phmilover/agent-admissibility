#!/usr/bin/env bash
# Single-command verification gate for agent-admissibility (board + context/harness doctor + pytest).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
cd "$ROOT"

echo "[1/3] Checking blackboard invariants..."
python3 scripts/board.py --check

echo "[2/3] Running context & harness doctor..."
python3 scripts/doctor.py

echo "[3/3] Running harness unit & statistical tests..."
if command -v uv >/dev/null 2>&1; then
  PYTHONPATH=. uv run --with pytest pytest -q tests/
else
  PYTHONPATH=. python3 -m pytest -q tests/
fi

echo "ALL CHECKS PASSED."
