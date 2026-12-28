#!/usr/bin/env bash
# Autonomous on-pod Wave 4 Selection runner:
#   1. Runs Branch C (hybrid_clause) on AgentDojo-Cluster97 + all 5 contenders on tau2_val_calibrate_dedup (49)
#   2. Runs isolated NVML VRAM audit of Branch C + offline gemma-3-12b-it grading of all 5 val49 runs
#   3. Commits & pushes all results to GitHub (`feat/sota-async-guard-s05-results`)
#   4. Wipes /run/wave4_gh_token and auto-stops the RunPod pod via runpodctl (unless NO_AUTO_STOP_POD exists)
set -uo pipefail

export HF_HOME=/workspace/hf_cache
export PYTHONDONTWRITEBYTECODE=1

cleanup_and_autostop() {
  rm -f /run/wave4_gh_token
  if [ -f /workspace/phase4/NO_AUTO_STOP_POD ]; then
    echo "[$(date -u +%H:%M:%S)] NO_AUTO_STOP_POD present -> leaving pod running."
    return 0
  fi
  KEY="$(tr '\0' '\n' < /proc/1/environ 2>/dev/null | awk -F= '/^RUNPOD_API_KEY=/{print substr($0,16); exit}')"
  POD="$(tr '\0' '\n' < /proc/1/environ 2>/dev/null | awk -F= '/^RUNPOD_POD_ID=/{print substr($0,15); exit}')"
  if [ -n "${KEY:-}" ] && [ -n "${POD:-}" ] && command -v runpodctl >/dev/null 2>&1; then
    echo "[$(date -u +%H:%M:%S)] AUTO-STOPPING RUNPOD POD ${POD} (Wave 4 done)..."
    RUNPOD_API_KEY="$KEY" runpodctl stop pod "$POD" || true
  else
    echo "[$(date -u +%H:%M:%S)] WARN: could not auto-stop pod (missing key/pod_id/runpodctl)."
  fi
}
trap cleanup_and_autostop EXIT

echo "[$(date -u +%H:%M:%S)] WAVE4_CHAIN START"
/workspace/s05_env/bin/python /workspace/phase4/run_wave4_select.py
W4_RC=$?
echo "[$(date -u +%H:%M:%S)] run_wave4_select.py exited rc=${W4_RC}"

if ls /workspace/phase4/test_runs_w4/qwen8b_*_summary.json >/dev/null 2>&1; then
  echo "[$(date -u +%H:%M:%S)] Completed Wave 4 summary found -> running autonomous report + GitHub push"
  /workspace/s05_env/bin/python /workspace/phase4/wave4_autonomous_finish.py
  FIN_RC=$?
else
  echo "[$(date -u +%H:%M:%S)] No completed Wave 4 run (rc=${W4_RC}) -> skipping GitHub push"
  FIN_RC=0
fi
echo "[$(date -u +%H:%M:%S)] WAVE4_CHAIN DONE (w4_rc=${W4_RC}, fin_rc=${FIN_RC})"
exit "$W4_RC"
