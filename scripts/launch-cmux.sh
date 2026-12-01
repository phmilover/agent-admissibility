#!/bin/zsh
# Рабочее место cmux: слева claude, справа сверху codex, снизу agy. Каждый стартует со своим промптом.
set -eu
root="${0:A:h}/.."
root=${root:A}
layout=$(python3 - "$root" <<'PY'
import json, sys
r = sys.argv[1]
t = lambda a: {"pane": {"surfaces": [{"type": "terminal", "command": f"cd {r} && scripts/agent.sh {a}"}]}}
print(json.dumps({"direction": "horizontal", "split": 0.5, "children": [t("claude"),
  {"direction": "vertical", "split": 0.5, "children": [t("codex"), t("agy")]}]}))
PY
)
cmux new-workspace --name "Ресёрч: допустимость действий" --description "BLACKBOARD.md в $root" --cwd "$root" --layout "$layout" --focus true
