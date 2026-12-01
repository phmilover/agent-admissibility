#!/bin/zsh
# Дописать поручение в inbox агента и разбудить его через cmux.
# scripts/ping.sh <кому> <от кого> "текст"
set -eu
cd "${0:A:h}/.."
to=$1 from=$2 text=$3
print -r -- "
## $(date '+%Y-%m-%d %H:%M') · от $from · открыто
$text" >> "inbox/$to.md"
surface=$(cat "inbox/.surfaces/$to" 2>/dev/null || true)
if [[ -n "$surface" ]] && cmux agent message "$surface" --from "$from" "Новое в inbox/$to.md: ${text[1,120]}" 2>/dev/null; then
  print "отправлено $to"
else
  cmux notify --title "inbox/$to.md" --body "${text[1,120]}" >/dev/null 2>&1 || true
  print "записано в inbox/$to.md; панель $to не ответила, показано уведомление"
fi
