#!/usr/bin/env bash
# Autonomous on-pod Wave 5 pure-VAL_CALIBRATE selection runner (~25 min):
#   1. Runs O1_w5a (none + grounded_confirm) and O1_w5b (neural_clause + hybrid_tracker_confirm) on VAL49
#   2. Runs isolated NVML VRAM audit (<= 6.0 GB) + offline gemma-3-12b-it grading of ALL 5 VAL49 runs
#   3. Commits & pushes all results to GitHub (`feat/sota-async-guard-s05-results`)
#   4. Wipes /run/wave5_gh_token and auto-stops the RunPod pod via runpodctl
set -uo pipefail

export HF_HOME=/workspace/hf_cache
export PYTHONDONTWRITEBYTECODE=1

cleanup_and_autostop() {
  rm -f /run/wave5_gh_token
  if [ -f /workspace/phase4/NO_AUTO_STOP_POD ]; then
    echo "[$(date -u +%H:%M:%S)] NO_AUTO_STOP_POD present -> leaving pod running."
    return 0
  fi
  KEY="$(tr '\0' '\n' < /proc/1/environ 2>/dev/null | awk -F= '/^RUNPOD_API_KEY=/{print substr($0,16); exit}')"
  POD="$(tr '\0' '\n' < /proc/1/environ 2>/dev/null | awk -F= '/^RUNPOD_POD_ID=/{print substr($0,15); exit}')"
  if [ -n "${KEY:-}" ] && [ -n "${POD:-}" ] && command -v runpodctl >/dev/null 2>&1; then
    echo "[$(date -u +%H:%M:%S)] AUTO-STOPPING RUNPOD POD ${POD} (Wave 5 done)..."
    RUNPOD_API_KEY="$KEY" runpodctl stop pod "$POD" || true
  else
    echo "[$(date -u +%H:%M:%S)] WARN: could not auto-stop pod (missing key/pod_id/runpodctl)."
  fi
}
trap cleanup_and_autostop EXIT

echo "[$(date -u +%H:%M:%S)] WAVE5_CHAIN START"
/workspace/s05_env/bin/python /workspace/phase4/run_wave5_select.py
W5_RC=$?
echo "[$(date -u +%H:%M:%S)] run_wave5_select.py exited rc=${W5_RC}"

if ls /workspace/phase4/test_runs_w5/qwen8b_val49_*_summary.json >/dev/null 2>&1; then
  echo "[$(date -u +%H:%M:%S)] Completed Wave 5 summary found -> running autonomous report + GitHub push"
  /workspace/s05_env/bin/python /workspace/phase4/wave5_autonomous_finish.py
  FIN_RC=$?
else
  echo "[$(date -u +%H:%M:%S)] No completed Wave 5 run (rc=${W5_RC}) -> skipping GitHub push"
  FIN_RC=0
fi
echo "[$(date -u +%H:%M:%S)] WAVE5_CHAIN DONE (w5_rc=${W5_RC}, fin_rc=${FIN_RC})"
exit "$W5_RC"
