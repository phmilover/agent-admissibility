#!/usr/bin/env bash
# Single-pod remote bootstrap for E03 (H01-H05) on RunPod GPU.
set -euo pipefail

WORKDIR="${1:-/workspace/e03_repo}"
cd "$WORKDIR"

echo "[bootstrap] GPU check:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

echo "[bootstrap] Installing lightweight Python dependencies (nnsight, scikit-learn, accelerate, transformers>=4.51)..."
python3 -m pip install -q --upgrade pip
python3 -m pip install -q "transformers>=4.51.0" "accelerate>=0.34.0" "nnsight>=0.4.0" "scikit-learn>=1.5.0" "huggingface_hub>=0.25.0"

export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$WORKDIR"

echo "[bootstrap] Running consolidated E03 single-pod batch (H01-H05)..."
python3 -u experiments/e03_gpu_runs/run_e03_all.py --out-dir experiments/e03_gpu_runs 2>&1 | tee experiments/e03_gpu_runs/run_e03.log
echo "[bootstrap] E03 batch finished successfully."
