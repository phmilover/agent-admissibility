#!/usr/bin/env bash
# Usage: run-investigation.sh UPSTREAM_CHECKOUT RUN_DIRECTORY [TASK_DIRECTORY]
set -euo pipefail

run_investigation() {
upstream=$(cd "$1" && pwd -P)
mkdir -p "$2"
run_dir=$(cd "$2" && pwd -P)
task=$(cd "${3:-$(dirname "$0")/task}" && pwd -P)
image=agentic-scientist/interp-investigate:f8ae47d
revision=$(git -C "$upstream" rev-parse HEAD)
[[ "$revision" == f8ae47d324edcb6c0d430552f1c7729748c0d411 ]]
# Use the same parser as the idea-generation prompt, before starting any worker.
(
    cd "$upstream"
    .venv/bin/python - "$task" <<'PYTHON'
import sys
from pathlib import Path
from src.investigation.files import read_task_sections

goal, rubrics, path = read_task_sections(Path(sys.argv[1]))
for title, section in (("Goal", goal), ("Rubrics", rubrics)):
    if section.startswith("(missing "):
        raise SystemExit(f"{path}: Sakana cannot read a nonempty {title} section")
PYTHON
)
docker image inspect "$image" >/dev/null
cd "$upstream"
export AGENTIC_TEMP_ROOT="${AGENTIC_TEMP_ROOT:-$HOME/Library/Caches/agsci-temp}"
export AGENT_CONTAINER_MOUNT_DOCKER_SOCK=0 AGENT_CONTAINER_DISABLE_HOST_GATEWAY=1
mkdir -p "$AGENTIC_TEMP_ROOT"
umask 077
auth=$(mktemp -d "$AGENTIC_TEMP_ROOT/worker-auth.XXXXXXXX")
cleanup_credentials() {
    rm -rf -- "$auth"
    if [[ -d "$run_dir/investigation" ]]; then
        find "$run_dir/investigation" -type f -path '*/.agent_home/.codex/auth.json' -delete
    fi
}
trap cleanup_credentials EXIT
mkdir "$auth/.codex"
cp "${CODEX_AUTH_FILE:-$HOME/.codex/auth.json}" "$auth/.codex/auth.json"
if [[ -e "$run_dir/task" || -e "$run_dir/investigation" ]]; then
    echo "Expected a fresh run directory" >&2
    exit 2
fi
cp -R "$task" "$run_dir/task"
.venv/bin/agsci investigate agent.name=codex "agent.model=${AGSCI_CODEX_MODEL:-gpt-5.6-sol}" \
  "paths.task_dir=$run_dir/task" "paths.results_dir=$run_dir/investigation" \
  container.enabled=true "container.auth_root=$auth" container.env_file="" \
  container.network=bridge "container.image=$image" \
  execution.workers=2 execution.max_idea_cycles=2 execution.max_program_evals_per_attempt=1 \
  execution.isolate_worker_memory=true execution.harness_evaluated_attempts=true
}

# Parse the complete run before starting a worker. Exit from this parsed line,
# even if the checkout changes while the child processes are active.
run_investigation "$@"; exit "$?"
