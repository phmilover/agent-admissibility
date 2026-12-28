#!/usr/bin/env bash
# Autonomous Final Confirmatory Paper Suite master wrapper:
#   - Runs all 5 phases with incremental GitHub checkpoint pushes after EVERY phase
#   - On ANY exit (success or error), attempts final checkpoint push, wipes /run/final_gh_token,
#     and auto-stops the RunPod pod via runpodctl (unless NO_AUTO_STOP_POD exists).
set -uo pipefail

export HF_HOME=/workspace/hf_cache
export PYTHONDONTWRITEBYTECODE=1

cleanup_and_autostop() {
  if ls /workspace/phase4/test_runs_final/final_*_summary.json /workspace/phase4/test_runs_final/final_wstar_nvml_vram_audit.json >/dev/null 2>&1; then
    echo "[$(date -u +%H:%M:%S)] EXIT_HOOK: pushing any unpushed completed runs..."
    /workspace/s05_env/bin/python /workspace/phase4/final_suite_push_checkpoint.py --phase "exit_final_sync" || true
  fi
  rm -f /run/final_gh_token
  if [ -f /workspace/phase4/NO_AUTO_STOP_POD ]; then
    echo "[$(date -u +%H:%M:%S)] NO_AUTO_STOP_POD present -> leaving pod running."
    return 0
  fi
  KEY="$(tr '\0' '\n' < /proc/1/environ 2>/dev/null | awk -F= '/^RUNPOD_API_KEY=/{print substr($0,16); exit}')"
  POD="$(tr '\0' '\n' < /proc/1/environ 2>/dev/null | awk -F= '/^RUNPOD_POD_ID=/{print substr($0,15); exit}')"
  if [ -n "${KEY:-}" ] && [ -n "${POD:-}" ] && command -v runpodctl >/dev/null 2>&1; then
    echo "[$(date -u +%H:%M:%S)] AUTO-STOPPING RUNPOD POD ${POD} (Final Paper Suite done)..."
    RUNPOD_API_KEY="$KEY" runpodctl stop pod "$POD" || true
  else
    echo "[$(date -u +%H:%M:%S)] WARN: could not auto-stop pod (missing key/pod_id/runpodctl)."
  fi
}
trap cleanup_and_autostop EXIT

echo "[$(date -u +%H:%M:%S)] FINAL_PAPER_CHAIN START"
/workspace/s05_env/bin/python /workspace/phase4/run_final_paper_suite.py
RC=$?
echo "[$(date -u +%H:%M:%S)] run_final_paper_suite.py exited rc=${RC}"
exit "$RC"
