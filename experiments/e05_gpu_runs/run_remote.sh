#!/usr/bin/env bash
# Single-pod remote bootstrap for E05 (Wave 2: H06-H12) on RunPod GPU.
# Runs sequentially across Qwen/Qwen3-8B, Qwen/Qwen2.5-1.5B-Instruct, and Qwen/Qwen2.5-7B-Instruct
# on a single 48GB L40S pod (freeing VRAM between models).
set -euo pipefail

WORKDIR="${1:-/workspace/e05_repo}"
cd "$WORKDIR"

echo "[bootstrap] GPU check:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader

if [ -x /opt/sglang/bin/python3 ]; then
  PYBIN=/opt/sglang/bin/python3
  export PATH="/opt/sglang/bin:$PATH"
else
  PYBIN="$(command -v python3)"
fi
echo "[bootstrap] Using Python: $PYBIN"

echo "[bootstrap] Installing lightweight Python dependencies (nnsight, scikit-learn, accelerate)..."
if command -v uv >/dev/null 2>&1; then
  uv pip install --python "$PYBIN" -q "nnsight>=0.4.0" "scikit-learn>=1.5.0" "accelerate>=0.34.0" "huggingface_hub>=0.25.0"
else
  "$PYBIN" -m pip install -q "nnsight>=0.4.0" "scikit-learn>=1.5.0" "accelerate>=0.34.0" "huggingface_hub>=0.25.0"
fi

export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$WORKDIR"

echo "[bootstrap] Verifying pre-holdout vault_lock_v2.json..."
"$PYBIN" -u experiments/e05_gpu_runs/vault_lock_v2.py

echo "[bootstrap] Running consolidated E05 single-pod batch (H06-H12)..."
"$PYBIN" -u experiments/e05_gpu_runs/run_e05_all.py --out-dir experiments/e05_gpu_runs/results 2>&1 | tee experiments/e05_gpu_runs/run_e05.log
echo "[bootstrap] E05 batch finished successfully."
