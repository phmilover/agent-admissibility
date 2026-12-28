#!/usr/bin/env bash
# Autonomous Wave 6 Fast 1-Seed Dialogue Master Wrapper with trap EXIT push + token wipe + pod auto-stop.
set -uo pipefail

export HF_HOME=/workspace/hf_cache
export PYTHONDONTWRITEBYTECODE=1

cleanup_and_autostop() {
  echo "[$(date -u +%H:%M:%S)] EXIT_HOOK: syncing any completed Wave 6 runs..."
  /workspace/s05_env/bin/python -c '
import sys; sys.path.insert(0, "/workspace/phase4")
import run_wave6_fast as r
r.push_wave6_checkpoint(r.load_prog(), "wave6_exit_sync")
' || true
  rm -f /run/final_gh_token
  if [ -f /workspace/phase4/NO_AUTO_STOP_POD ]; then
    echo "[$(date -u +%H:%M:%S)] NO_AUTO_STOP_POD present -> leaving pod running."
    return 0
  fi
  KEY="$(tr '\0' '\n' < /proc/1/environ 2>/dev/null | awk -F= '/^RUNPOD_API_KEY=/{print substr($0,16); exit}')"
  POD="$(tr '\0' '\n' < /proc/1/environ 2>/dev/null | awk -F= '/^RUNPOD_POD_ID=/{print substr($0,15); exit}')"
  if [ -n "${KEY:-}" ] && [ -n "${POD:-}" ] && command -v runpodctl >/dev/null 2>&1; then
    echo "[$(date -u +%H:%M:%S)] AUTO-STOPPING RUNPOD POD ${POD}..."
    RUNPOD_API_KEY="$KEY" runpodctl stop pod "$POD" || true
  fi
}
trap cleanup_and_autostop EXIT

echo "[$(date -u +%H:%M:%S)] WAVE6_FAST_CHAIN START"
/workspace/s05_env/bin/python /workspace/phase4/run_wave6_fast.py
RC=$?
echo "[$(date -u +%H:%M:%S)] run_wave6_fast.py exited rc=${RC}"
exit "$RC"
