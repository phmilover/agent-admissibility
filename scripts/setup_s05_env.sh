#!/usr/bin/env bash
# Reproducible bootstrap for `sota_guard_eval` on local macOS dev OR remote RTX PRO 6000 pod.
# Clones and installs exact pinned upstream SHAs of tau2-bench, AgentDojo, and TACT-Bench.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd -P)"
VENV_DIR="${S05_VENV_DIR:-$ROOT/.venv_s05}"
UPSTREAM_DIR="${S05_UPSTREAM_DIR:-$ROOT/.upstream_cache}"
PYTHON_BIN="${S05_PYTHON:-3.12}"
PROVIDER_CONSTRAINTS="$ROOT/scripts/s05-provider-constraints.txt"

TAU2_REPO="https://github.com/sierra-research/tau2-bench.git"
TAU2_SHA="9daa383b5fe51615248e320759c86a9e100ba5fa"

AGENTDOJO_REPO="https://github.com/ethz-spylab/agentdojo.git"
AGENTDOJO_SHA="089ed468cf3ed0322acc66b0211f26d9d90dbf60"

TACT_REPO="https://github.com/TACT-Bench/TACT-Bench.git"
TACT_SHA="839740f00624719c8f8731767420201448b7338f"

mkdir -p "$UPSTREAM_DIR"

clone_and_pin() {
  local name="$1"
  local url="$2"
  local sha="$3"
  local target="$UPSTREAM_DIR/$name"
  if [ ! -d "$target/.git" ]; then
    git clone "$url" "$target"
  fi
  git -C "$target" fetch --depth 1 origin "$sha" 2>/dev/null || git -C "$target" fetch origin
  git -C "$target" checkout --force "$sha"
  echo "[pinned] $name -> $(git -C "$target" rev-parse HEAD)"
}

clone_and_pin "tau2-bench" "$TAU2_REPO" "$TAU2_SHA"
clone_and_pin "agentdojo" "$AGENTDOJO_REPO" "$AGENTDOJO_SHA"
clone_and_pin "TACTBench" "$TACT_REPO" "$TACT_SHA"

if [ ! -x "$VENV_DIR/bin/python" ]; then
  uv venv --python "$PYTHON_BIN" "$VENV_DIR"
fi

uv pip install --python "$VENV_DIR/bin/python" \
  pytest pytest-asyncio httpx openai pydantic pyyaml numpy scipy termcolor nvidia-ml-py z3-solver

uv pip install --python "$VENV_DIR/bin/python" --constraint "$PROVIDER_CONSTRAINTS" \
  -e "$UPSTREAM_DIR/tau2-bench[knowledge]" \
  -e "$UPSTREAM_DIR/agentdojo"

uv pip install --python "$VENV_DIR/bin/python" --constraint "$PROVIDER_CONSTRAINTS" \
  -e "$UPSTREAM_DIR/TACTBench"

echo ""
echo "S05 environment ready:"
echo "  VENV:         $VENV_DIR"
echo "  TAU2_DATA_DIR:$UPSTREAM_DIR/tau2-bench/data"
echo "  Verify:       TAU2_DATA_DIR=$UPSTREAM_DIR/tau2-bench/data PYTHONPATH=$ROOT $VENV_DIR/bin/python -m sota_guard_eval.cli verify-manifests"
