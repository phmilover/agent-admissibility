#!/usr/bin/env bash
# Start after the original GPU tests have released the device.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
env_bin=/tmp/consent-transfer/env/bin
until test -s SHA256SUMS; do sleep 2; done
export VLLM_NO_USAGE_STATS=1 HF_HUB_DISABLE_TELEMETRY=1
setsid "$env_bin/vllm" serve Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --dtype bfloat16 --max-model-len 2048 --enable-auto-tool-choice --tool-call-parser hermes --host 127.0.0.1 --port 8000 --enforce-eager --gpu-memory-utilization 0.85 --max-num-seqs 8 > inflected-server.log 2>&1 &
server_pid=$!
cleanup() { kill -TERM -- "-$server_pid" 2>/dev/null || true; }
trap cleanup EXIT
until curl -sf http://127.0.0.1:8000/v1/models > /dev/null; do kill -0 "$server_pid"; sleep 2; done
"$env_bin/python" survey.py inflected-cases.jsonl inflected-native.jsonl
cleanup
wait "$server_pid" || true
trap - EXIT
"$env_bin/python" attribute.py inflected-cases.jsonl inflected-native.jsonl inflected-scores.jsonl
sha256sum inflected-cases.jsonl inflected-native.jsonl inflected-scores.jsonl > inflected-sha256
