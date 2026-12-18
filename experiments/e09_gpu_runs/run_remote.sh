#!/usr/bin/env bash
# Single-pod RTX PRO 6000 (96GB VRAM) bootstrap for E09 (Wave 4: H27-H34).
set -euo pipefail

WORKDIR="${1:-/workspace/e09_repo}"
cd "$WORKDIR"

echo "[e09-bootstrap] GPU & Disk pre-flight check:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
df -h /

if [ -x /opt/sglang/bin/python3 ]; then
  PYBIN=/opt/sglang/bin/python3
  export PATH="/opt/sglang/bin:$PATH"
else
  PYBIN="$(command -v python3)"
fi
echo "[e09-bootstrap] Using Python: $PYBIN"

# Upgrade only if missing nnsight/sklearn or if Gemma-4 architecture class is absent in installed transformers
NEEDS_UPGRADE="$("$PYBIN" - <<'PY'
try:
    import nnsight, sklearn, accelerate, huggingface_hub  # noqa: F401
    from transformers import AutoModelForImageTextToText  # noqa: F401
    import transformers
    ver_parts = tuple(int(x) for x in transformers.__version__.split(".")[:2])
    print("no" if ver_parts >= (4, 51) else "yes")
except Exception:
    print("yes")
PY
)"
if [ "$NEEDS_UPGRADE" = "yes" ]; then
  echo "[e09-bootstrap] Installing/upgrading dependencies cleanly..."
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$PYBIN" -q --upgrade "transformers>=4.51.0" "nnsight>=0.4.0" "scikit-learn>=1.5.0" "accelerate>=0.34.0" "huggingface_hub>=0.28.0"
  else
    "$PYBIN" -m pip install -q --upgrade "transformers>=4.51.0" "nnsight>=0.4.0" "scikit-learn>=1.5.0" "accelerate>=0.34.0" "huggingface_hub>=0.28.0"
  fi
fi

"$PYBIN" - <<'PY'
import torch, transformers, nnsight, sklearn
print(f"[e09-bootstrap] versions: torch={torch.__version__} transformers={transformers.__version__} nnsight={getattr(nnsight,'__version__','?')} sklearn={sklearn.__version__}")
print(f"[e09-bootstrap] cuda={torch.cuda.is_available()} device={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'}")
PY

export HF_HUB_DISABLE_TELEMETRY=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH="$WORKDIR"

echo "[e09-bootstrap] Verifying pre-holdout vault_lock_v4.json..."
"$PYBIN" -u experiments/e09_gpu_runs/vault_lock_v4.py --verify

echo "[e09-bootstrap] Launching consolidated E09 RTX PRO 6000 run (Phases 1 -> 2 -> 3)..."
"$PYBIN" -u experiments/e09_gpu_runs/run_e09_all.py --out-dir experiments/e09_gpu_runs/results --phase all 2>&1 | tee /tmp/run_e09_py.log
echo "[e09-bootstrap] E09 batch finished successfully."
