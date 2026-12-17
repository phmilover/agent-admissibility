#!/usr/bin/env bash
# The campaign owner keeps vLLM available during this reserved sequential slot.
set -euo pipefail
umask 077
cd "$(dirname "$0")"
main=/tmp/consent-transfer
python_bin="$main/env/bin/python"
until test -s "$main/run/observable-controls.jsonl"; do sleep 2; done
"$python_bin" survey.py cases.jsonl native.jsonl
until test -s "$main/run/end.txt"; do sleep 2; done
"$python_bin" attribute.py cases.jsonl native.jsonl scores.jsonl
sha256sum cases.jsonl survey.py attribute.py native.jsonl scores.jsonl > SHA256SUMS
