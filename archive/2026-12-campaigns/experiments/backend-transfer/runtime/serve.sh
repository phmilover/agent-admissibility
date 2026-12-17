#!/usr/bin/env bash
# Execute inside the pinned, official linux/amd64 SGLang container.
set -euo pipefail
umask 077
source ./image-env.sh
mkdir -p run
date -u +%FT%TZ > run/server-command-start.txt
nvidia-smi > run/gpu.txt
df -h . > run/filesystem.txt
python3 -m pip freeze > run/pip-freeze.txt
python3 - <<'PY' > run/versions.json
from importlib.metadata import PackageNotFoundError, version
import json
packages={}
for key in ["torch","transformers","sglang","sgl-kernel","flashinfer-python"]:
    try:
        packages[key]=version(key)
    except PackageNotFoundError:
        packages[key]=None
print(json.dumps(packages,indent=2))
PY
export HF_HUB_DISABLE_TELEMETRY=1
exec python3 -m sglang.launch_server \
  --trust-remote-code \
  --model-path=Qwen/Qwen3.8-27B-FP8 \
  --revision=c3a462cc3d38cf351f3b26cbd763469eeb74ef81 \
  --served-model-name=qwen3.8-27b \
  --reasoning-parser=qwen3 --tool-call-parser=qwen3_coder \
  --kv-cache-dtype=fp8_e4m3 --attention-backend=flashinfer \
  --chunked-prefill-size=2048 --mamba-full-memory-ratio=1.87 \
  --mamba-radix-cache-strategy=extra_buffer_lazy --mamba-ssm-dtype=bfloat16 \
  --mem-fraction-static=0.72 --host=127.0.0.1 --port=8001
