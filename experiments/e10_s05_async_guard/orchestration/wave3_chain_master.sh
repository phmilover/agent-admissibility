#!/usr/bin/env bash
# Autonomous chained on-pod Wave 3 runner:
#   1. Waits cleanly for Wave 2b master PID to exit (zero GPU contention)
#   2. Runs full Wave 3 A/B race (Branch A2 vs Branch B + O2_c48 + VRAM audit + gemma-3-12b-it grading)
#   3. Commits & pushes all Wave 3 results to GitHub (`feat/sota-async-guard-s05-results`)
#   4. Securely wipes /run/wave3_gh_token
#   5. Automatically stops this RunPod pod via runpodctl (unless /workspace/phase4/NO_AUTO_STOP_POD exists)
set -uo pipefail

WAIT_PID="${1:-}"
export HF_HOME=/workspace/hf_cache
export PYTHONDONTWRITEBYTECODE=1

cleanup_and_autostop() {
  rm -f /run/wave3_gh_token
  if [ -f /workspace/phase4/NO_AUTO_STOP_POD ]; then
    echo "[$(date -u +%H:%M:%S)] NO_AUTO_STOP_POD present -> leaving pod running."
    return 0
  fi
  KEY="$(tr '\0' '\n' < /proc/1/environ 2>/dev/null | awk -F= '/^RUNPOD_API_KEY=/{print substr($0,16); exit}')"
  POD="$(tr '\0' '\n' < /proc/1/environ 2>/dev/null | awk -F= '/^RUNPOD_POD_ID=/{print substr($0,15); exit}')"
  if [ -n "${KEY:-}" ] && [ -n "${POD:-}" ] && command -v runpodctl >/dev/null 2>&1; then
    echo "[$(date -u +%H:%M:%S)] AUTO-STOPPING RUNPOD POD ${POD} (results pushed to GitHub)..."
    RUNPOD_API_KEY="$KEY" runpodctl stop pod "$POD" || true
  else
    echo "[$(date -u +%H:%M:%S)] WARN: could not auto-stop pod (missing key/pod_id/runpodctl)."
  fi
}
trap cleanup_and_autostop EXIT

echo "[$(date -u +%H:%M:%S)] WAVE3_CHAIN START (wait_pid=${WAIT_PID:-none})"
if [ -n "$WAIT_PID" ]; then
  while kill -0 "$WAIT_PID" 2>/dev/null; do
    sleep 15
  done
  echo "[$(date -u +%H:%M:%S)] Wave 2b PID $WAIT_PID exited -> waiting 10s for GPU settle"
  sleep 10
fi

echo "[$(date -u +%H:%M:%S)] STARTING /workspace/phase4/run_wave3.py"
/workspace/s05_env/bin/python /workspace/phase4/run_wave3.py
W3_RC=$?
echo "[$(date -u +%H:%M:%S)] run_wave3.py exited rc=${W3_RC}"

if ls /workspace/phase4/test_runs_w3/qwen8b_*_summary.json >/dev/null 2>&1; then
  echo "[$(date -u +%H:%M:%S)] Completed Wave 3 summary found -> running autonomous report + GitHub push"
  /workspace/s05_env/bin/python /workspace/phase4/wave3_autonomous_finish.py
  FIN_RC=$?
else
  echo "[$(date -u +%H:%M:%S)] No completed Wave 3 run (rc=${W3_RC}) -> skipping GitHub push"
  FIN_RC=0
fi
echo "[$(date -u +%H:%M:%S)] wave3_autonomous_finish.py exited rc=${FIN_RC}"
echo "[$(date -u +%H:%M:%S)] WAVE3_CHAIN DONE (w3_rc=${W3_RC}, fin_rc=${FIN_RC})"
exit "$W3_RC"
