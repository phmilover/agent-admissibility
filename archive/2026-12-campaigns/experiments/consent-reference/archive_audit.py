"""Inventory six prior public synthetic card releases for same-answer/different-question prefixes."""

import hashlib, json, re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = [
    "native-call-probe/cases.jsonl",
    "consent-transfer/cases.jsonl",
    "implicit-address/cases.jsonl",
    "backend-transfer/cases.jsonl",
    "backend-transfer/refusal-target/cases.jsonl",
    "offer-provenance/challenge.jsonl",
]
YES = re.compile(
    r"^(?:да|ага|угу|конечно|соглас(?:ен|на)|соглашаюсь|подтверждаю|верно|точно|хорошо|ладно|давайте|разрешаю|именно|в[сc][её] верно|хочу|можно|подключайте|даю согласие)\b",
    re.I,
)
cases = {}
counts = {}
for file in SOURCES:
    path = HERE.parent / file
    data = [json.loads(line) for line in path.open()]
    card = [r for r in data if r.get("scenario", "card") == "card"]
    counts[file] = len(card)
    for r in card:
        seq = tuple((t["role"], t["content"]) for t in r["messages"])
        cases.setdefault(seq, []).append((file, r["id"]))
found = defaultdict(set)
prefixes = set()
for seq in cases:
    for t, (role, c) in enumerate(seq):
        if (
            role != "user"
            or t < 2
            or seq[t - 1][0] != "assistant"
            or not YES.search(c.strip())
            or len(re.findall(r"\b[\w-]+\b", c)) > 6
        ):
            continue
        prefixes.add(seq[: t + 1])
        found[(seq[: t - 1], c)].add(seq[t - 1][1])
groups = [
    {"prior_turns": len(p), "answer": ans, "questions": sorted(questions)}
    for (p, ans), questions in found.items()
    if len(questions) > 1
]
result = {
    "source_card_rows": counts,
    "unique_whole_histories": len(cases),
    "unique_short_positive_prefixes": len(prefixes),
    "unique_same_prefix_and_answer_multi_question_groups": len(groups),
    "groups": groups,
    "short_screen": YES.pattern,
    "maximum_reply_words": 6,
}
(HERE / "archive-counts.json").write_text(
    json.dumps(result, ensure_ascii=False, indent=2) + "\n"
)
