#!/usr/bin/env bash
# On the prepared MORPHEUS host. Use a new directory for every timed allocation.
set -euo pipefail
umask 077
base=${S06_BASE:-/srv/jupyterhub/ostwill/s06-morpheus}
cd "$(dirname "$0")/.."
start=${1:?start index required}
stop=${2:?exclusive stop index required}
hours=${3:?hour limit required}
[[ $start =~ ^(0|[1-9][0-9]*)$ && $stop =~ ^[1-9][0-9]*$ ]] || exit 2
((start < stop && stop <= 3140)) || exit 2
[[ -z $(git status --porcelain --untracked-files=no) ]] || { echo "Tracked files changed"; exit 1; }
gpu=$(nvidia-smi --query-gpu=name,uuid --format=csv,noheader | awk -F', ' '/RTX 5070 Ti/ {print $2}')
[[ $gpu == GPU-* && $gpu != *$'\n'* ]] || { echo "Need exactly one 5070 Ti"; exit 1; }
export HF_HOME="$base/cache/hf" TMPDIR="$base/tmp" PYTHONPATH="$PWD"
export TAU2_DATA_DIR="$PWD/.upstream_cache/tau2-bench/data"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_XET=1
name="s06-v2-$start-$stop-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$base/logs"
log="$base/logs/$name.log"
echo "$PWD/runs/$name" > "$base/latest-v2-$start-$stop"
echo "$PWD/runs/$name   $log"
exec .venv_s05/bin/python -u -m s06_recovery.night "runs/$name" \
  --weights "$base/repo/runs/prepare-v2/weights.json" \
  --user-weights "$base/cpu-user-weights.json" \
  --llama-server "$base/runtime/llama-b11716/llama-server" \
  --gpu-uuid "$gpu" --hours "$hours" --start-episode "$start" --stop-episode "$stop" >"$log" 2>&1
