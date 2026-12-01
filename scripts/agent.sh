#!/bin/zsh
# Запуск агента в панели cmux: запоминает панель агента и передаёт стартовый промпт.
# scripts/agent.sh claude|codex|agy
set -eu
cd "${0:A:h}/.."
name=$1
[[ -n "${CMUX_SURFACE_ID:-}" ]] && print -r -- "$CMUX_SURFACE_ID" > "inbox/.surfaces/$name"
prompt=$(<"prompts/kickoff-$name.md")
case $name in
  claude) exec claude "$prompt" ;;
  codex)  exec codex "$prompt" ;;
  agy)    exec agy -i "$prompt" ;;
  *) print -u2 "неизвестный агент: $name"; exit 2 ;;
esac
