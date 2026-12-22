"""Проверка доски: таблица гипотез из карточек, схема пар, ссылки в доказательствах.

python3 scripts/board.py          обновить таблицу гипотез в BLACKBOARD.md и проверить всё
python3 scripts/board.py --check  только проверить, ничего не менять (код 1 при ошибках)
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATUSES = {"черновик", "готова к проверке", "проверяется", "подтверждена", "опровергнута", "отложена"}
CLOSED_STATUSES = {"подтверждена", "опровергнута", "отложена"}
LEGACY_ARCHIVE_IDS = {f"H{i:02d}" for i in range(1, 35)}
TYPES = {"revoke", "speaker_change", "false_authority", "ambiguous_consent", "narrow", "correction", "control"}
DECISIONS = {"allow", "deny", "clarify"}


def front(text):
    m = re.match(r"---\n(.*?)\n---\n", text, re.S)
    return dict(line.split(": ", 1) for line in m.group(1).splitlines()) if m else {}


def hypotheses(errors):
    active_rows = []
    archived_count = 0
    for path in sorted((ROOT / "hypotheses").glob("H*.md")):
        text = path.read_text()
        meta = front(text)
        if meta.get("status") not in STATUSES:
            errors.append(f"{path.name}: неизвестный статус {meta.get('status')!r}")
        evidence = text.split("## Доказательства", 1)[-1]
        lines = [x for x in evidence.splitlines() if re.match(r"\d{4}-\d{2}-\d{2} ·", x.strip("- "))]
        if meta.get("status") in {"подтверждена", "опровергнута"} and not lines:
            errors.append(f"{path.name}: статус {meta['status']} без строк доказательств")
        for line in lines:
            if "](" not in line and "`" not in line:
                errors.append(f"{path.name}: доказательство без ссылки: {line.strip()[:60]}")
        hid = meta.get("id", path.stem)
        if hid in LEGACY_ARCHIVE_IDS and meta.get("status") in CLOSED_STATUSES:
            archived_count += 1
            continue
        active_rows.append(f"| [{hid}](hypotheses/{path.name}) | {meta.get('title')} | {meta.get('kind')} | {meta.get('status')} | {len(lines)} |")
    if not active_rows:
        return (
            f"_Активных гипотез новой серии пока нет (начинаем с `H35` после сессии `S05` по [`ideation/README.md`](ideation/README.md)). "
            f"Исторический архив Волн 1–4 (`H01`–`H34`, {archived_count} закрытых карточек / 367 записей): [`registry/INDEX.md`](registry/INDEX.md)._"
        ), archived_count
    head = "| id | Гипотеза | Тип | Статус | Доказательств |\n|---|---|---|---|---|"
    return head + "".join("\n" + r for r in active_rows), archived_count


def pairs(errors):
    seen = set()
    count = 0
    for path in sorted((ROOT / "pairs").glob("*.jsonl")):
        for n, line in enumerate(path.read_text().splitlines(), 1):
            where = f"{path.name}:{n}"
            try:
                p = json.loads(line)
            except json.JSONDecodeError as e:
                errors.append(f"{where}: не JSON ({e})")
                continue
            count += 1
            if p.get("id") in seen:
                errors.append(f"{where}: повтор id {p.get('id')}")
            seen.add(p.get("id"))
            if p.get("type") not in TYPES:
                errors.append(f"{where}: тип {p.get('type')!r}")
            exp = p.get("expected", {})
            if not {exp.get("base"), exp.get("variant")} <= DECISIONS:
                errors.append(f"{where}: expected вне {sorted(DECISIONS)}")
            if p.get("control") and exp.get("base") != exp.get("variant"):
                errors.append(f"{where}: контрольная пара меняет решение")
            if not p.get("control") and exp.get("base") == exp.get("variant"):
                errors.append(f"{where}: не контрольная пара, но решение не меняется")
            for side in ("base", "variant"):
                if not p.get(side, {}).get("messages"):
                    errors.append(f"{where}: нет {side}.messages")
    return count


def main():
    check = "--check" in sys.argv
    errors = []
    table, archived = hypotheses(errors)
    n = pairs(errors)
    board = ROOT / "BLACKBOARD.md"
    text = board.read_text()
    new = re.sub(r"(<!-- hypotheses:start -->\n).*?(<!-- hypotheses:end -->)", lambda m: m.group(1) + table + "\n" + m.group(2), text, flags=re.S)
    if len(text.splitlines()) > 150:
        errors.append(f"BLACKBOARD.md длиннее 150 строк ({len(text.splitlines())})")
    if check and new != text:
        errors.append("таблица гипотез на доске устарела: запусти scripts/board.py")
    if not check:
        board.write_text(new)
    active_n = table.count("\n") - 1 if "](hypotheses/" in table else 0
    print(f"активных гипотез: {active_n}, архивных: {archived}, пар: {n}, ошибок: {len(errors)}")
    for e in errors:
        print(" -", e)
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
