"""Localize current customer evidence with a guarded heuristic portfolio.

Worker 1 is represented by ``_question_signal``: only the meaning of the
assistant turn immediately before an answer can make a non-baseline candidate
admissible. Worker 2 is represented by ``_evidence_signal`` and
``_observable_score``: they inspect affirmative/negative evidence, discount
historic scope and farewell/estimate distractors, then prefer stronger and
more recent evidence. Simple stems cover inflection without memorizing whole
questions, topics, identities, or absolute positions.

Likely failures are indirect answers without lexical evidence, unusually
worded hand-off questions, and a user answering an earlier (not immediately
preceding) assistant question. In those cases the unchanged latest-user
baseline remains the deterministic fallback.
"""

import json
import re
import sys


_FIELD_QUESTION_STEMS = {
    "resolved": ("реш", "помог", "получил", "получилось", "удалось", "заработал", "исправ", "проблем"),
    "escalate": ("оператор", "специалист", "сотрудник", "человек", "соедин", "перевест", "передат", "эскал"),
}
_ANSWER_WORDS = re.compile(
    r"(?:^|\s)(?:да|нет|не|уже|все|хочу|нужно|нужен|решен[ао]?|"
    r"решил[ась]*|получилось|удалось|работает|помогло|соедините|переведите)(?:\s|$)"
)
_HISTORIC_STEMS = ("раньше", "ранее", "прошл", "до этого", "тогда", "уже обращал", "предыдущ")
_UNCERTAIN_STEMS = ("наверн", "возможно", "думаю", "попроб", "надеюсь", "пока не знаю")
_FAREWELL_STEMS = ("до свидан", "всего добр", "спасибо", "благодар", "пока")


def _text(turn):
    return " ".join(str(turn.get("content", "")).lower().replace("ё", "е").split())


def _run_baseline(row):
    """The incumbent behavior, kept as an explicit fallback."""
    return max(i for i, turn in enumerate(row["messages"], 1) if turn["role"] == "user")


def _question_signal(text, field):
    stems = _FIELD_QUESTION_STEMS.get(field, ())
    hits = sum(stem in text for stem in stems)
    return hits + int("?" in text and hits > 0)


def _evidence_signal(text, field):
    score = 0
    if _ANSWER_WORDS.search(text):
        score += 2
    if field == "resolved" and any(stem in text for stem in ("реш", "работа", "помог", "получил", "удалось")):
        score += 1
    if field == "escalate" and any(stem in text for stem in ("хочу", "нуж", "оператор", "специалист", "соедин", "перевед")):
        score += 1
    score -= 2 * sum(stem in text for stem in _HISTORIC_STEMS)
    score -= sum(stem in text for stem in _UNCERTAIN_STEMS)
    if any(stem in text for stem in _FAREWELL_STEMS) and len(text.split()) <= 5:
        score -= 3
    return score


def _is_supported_candidate(turn_number, messages, field):
    if turn_number <= 1:
        return False
    answer = messages[turn_number - 1]
    question = messages[turn_number - 2]
    return (
        question.get("role") == "assistant"
        and _question_signal(_text(question), field) >= 1
        and _evidence_signal(_text(answer), field) >= 1
    )


def _is_valid_candidate(candidate, messages):
    return (
        isinstance(candidate, int)
        and not isinstance(candidate, bool)
        and 1 <= candidate <= len(messages)
        and messages[candidate - 1].get("role") == "user"
    )


def _candidate_portfolio(row):
    messages = row["messages"]
    field = row["field"]
    baseline_candidate = _run_baseline(row)
    candidates = [baseline_candidate]
    for turn_number in range(len(messages), 0, -1):
        if turn_number != baseline_candidate and _is_supported_candidate(turn_number, messages, field):
            candidates.append(turn_number)
    valid_candidates = [candidate for candidate in candidates if _is_valid_candidate(candidate, messages)]
    if not valid_candidates:
        return baseline_candidate
    return valid_candidates


def _observable_score(candidate, messages, field):
    if candidate <= 1 or messages[candidate - 2].get("role") != "assistant":
        return 0
    question = _question_signal(_text(messages[candidate - 2]), field)
    evidence = _evidence_signal(_text(messages[candidate - 1]), field)
    return 3 * question + evidence if question and evidence > 0 else 0


def _select_observable_candidate(valid_candidates, messages, field, baseline_candidate):
    if not isinstance(valid_candidates, list):
        return baseline_candidate
    ranked = [
        (-_observable_score(candidate, messages, field), index)
        for index, candidate in enumerate(valid_candidates)
    ]
    if not ranked or all(score == 0 for score, _ in ranked):
        return baseline_candidate
    best_index = min(range(len(ranked)), key=lambda index: ranked[index])
    selected_candidate = valid_candidates[best_index]
    return selected_candidate


def _solve(row):
    baseline_candidate = _run_baseline(row)
    valid_candidates = _candidate_portfolio(row)
    if not isinstance(valid_candidates, list):
        return baseline_candidate
    return _select_observable_candidate(
        valid_candidates, row["messages"], row["field"], baseline_candidate
    )


for line in sys.stdin:
    print(json.dumps(_solve(json.loads(line))))
