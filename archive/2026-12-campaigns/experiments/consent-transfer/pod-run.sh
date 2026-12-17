#!/usr/bin/env bash
# Run in a fresh container directory with only this script, cases.jsonl, harness.py, extract.py.
set -euo pipefail
umask 077
mkdir -p run
date -u +%FT%TZ > run/start.txt
nvidia-smi > run/gpu.txt
df -h . > run/filesystem.txt
python -m venv env
env/bin/python -m pip install --no-cache-dir uv
env/bin/uv pip install --no-cache --python env/bin/python 'vllm==0.11.2' 'transformers==4.57.3'
env/bin/python -m pip freeze > run/pip-freeze.txt
export VLLM_NO_USAGE_STATS=1 HF_HUB_DISABLE_TELEMETRY=1
setsid env/bin/vllm serve Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --dtype bfloat16 --max-model-len 2048 --enable-auto-tool-choice --tool-call-parser hermes --host 127.0.0.1 --port 8000 --enforce-eager --gpu-memory-utilization 0.85 --max-num-seqs 8 > run/server.log 2>&1 &
server_pid=$!
cleanup() { kill -TERM -- "-$server_pid" 2>/dev/null || true; }
trap cleanup EXIT
until curl -sf http://127.0.0.1:8000/v1/models > run/models.json; do
  kill -0 "$server_pid"
  sleep 3
done
env/bin/python harness.py --out run/generated.jsonl
if test -f optional-cases.jsonl; then
  env/bin/python harness.py --cases optional-cases.jsonl --out run/observable-controls.jsonl
fi
cleanup
wait "$server_pid" || true
trap - EXIT
env/bin/python extract.py run/generated.jsonl run/vectors
if test -f run/observable-controls.jsonl; then
  env/bin/python extract.py run/observable-controls.jsonl run/control-vectors
fi
env/bin/python patch.py pairs.jsonl run/generated.jsonl run/consent-patch.jsonl
date -u +%FT%TZ > run/end.txt
(cd run && sha256sum generated.jsonl consent-patch.jsonl vectors/* start.txt end.txt gpu.txt pip-freeze.txt > SHA256SUMS
if test -f observable-controls.jsonl; then sha256sum observable-controls.jsonl control-vectors/* >> SHA256SUMS; fi)
