#!/usr/bin/env bash
# Single-pod remote bootstrap for E07 (Wave 3: H13-H26) on RunPod GPU.
# Runs sequentially across:
#   - Phase A1: Qwen/Qwen3-8B (BF16 via nnsight)
#   - Phase A2: Qwen/Qwen2.5-1.5B-Instruct & Qwen/Qwen2.5-0.5B-Instruct (BF16)
#   - Phase B:  Qwen/Qwen2.5-7B-Instruct (BF16 via nnsight)
# on a single 48GB L40S pod (with VRAM & HF cache cleanup if free disk < 35 GB).
set -euo pipefail

WORKDIR="${1:-/workspace/e07_repo}"
cd "$WORKDIR"

echo "[bootstrap] GPU & Disk check:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
df -h /

if [ -x /opt/sglang/bin/python3 ]; then
  PYBIN=/opt/sglang/bin/python3
  export PATH="/opt/sglang/bin:$PATH"
else
  PYBIN="$(command -v python3)"
fi
echo "[bootstrap] Using Python: $PYBIN"

echo "[bootstrap] Installing lightweight Python dependencies (nnsight, scikit-learn, accelerate, huggingface_hub)..."
if command -v uv >/dev/null 2>&1; then
  uv pip install --python "$PYBIN" -q "nnsight>=0.4.0" "scikit-learn>=1.5.0" "accelerate>=0.34.0" "huggingface_hub>=0.25.0"
else
  "$PYBIN" -m pip install -q "nnsight>=0.4.0" "scikit-learn>=1.5.0" "accelerate>=0.34.0" "huggingface_hub>=0.25.0"
fi

export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$WORKDIR"

echo "[bootstrap] Verifying pre-holdout vault_lock_v3.json..."
"$PYBIN" -u experiments/e07_gpu_runs/vault_lock_v3.py

echo "[bootstrap] Running consolidated E07 single-pod batch (H13-H26)..."
"$PYBIN" -u experiments/e07_gpu_runs/run_e07_all.py --out-dir experiments/e07_gpu_runs/results 2>&1 | tee /tmp/run_e07.log
echo "[bootstrap] E07 batch finished successfully."
