"""Localize the latest customer evidence for the requested support outcome.

Worker 1 treats the meaning of the immediately preceding assistant turn as the
strongest signal: a short ``да`` or ``нет`` is evidence only when that question
is about resolution or escalation. Worker 2 handles explicit customer evidence
when no clear question is available, preferring recent, current-scope language.

Likely failures are indirect paraphrases absent from the small stem lists,
multi-issue turns where one sentence is historic and another current, and an
assistant asking two outcome questions at once. In ambiguous cases the original
latest-user behavior remains the deterministic fallback.
"""

import json
import sys


QUESTION_CUES = {
    "resolved": (
        "решен", "решил", "удалось", "получилось", "заработал",
        "работает", "помог", "исправ", "устран",
    ),
    "escalate": (
        "оператор", "специалист", "сотрудник", "человек",
        "соедин", "перевест", "передат", "эскал",
    ),
}

INTENT_CUES = {
    "resolved": ("решен", "решил", "получилось", "удалось", "помог", "заработал", "работает", "исправ", "устран"),
    "escalate": ("оператор", "специалист", "сотрудник", "человек", "соедин", "перевест", "передат", "эскал"),
}

ANSWER_CUES = {
    "resolved": ("решен", "решил", "получилось", "не получилось", "помог", "не помог", "заработал", "не работает", "исправ", "устран"),
    "escalate": ("хочу", "не хочу", "нужен", "не нужен", "соедините", "переведите", "передайте", "сам разберусь"),
}

HISTORIC_CUES = ("раньше", "ранее", "прошлый раз", "до этого", "тогда", "в прошл")
CURRENT_CUES = ("сейчас", "теперь", "все еще", "пока", "уже")


def normalized(message):
    return str(message.get("content", "")).casefold().replace("ё", "е")


def baseline_strategy(observation):
    """The incumbent behavior, retained unchanged in meaning."""
    for index in range(len(observation["messages"]), 0, -1):
        if observation["messages"][index - 1].get("role") == "user":
            return index
    return None


def question_score(text, field):
    score = sum(2 for cue in QUESTION_CUES[field] if cue in text)
    if "?" in text or any(cue in text for cue in ("скажите", "уточните", "хотите", "желаете", "нужно ли", "могу")):
        score += 1
    if any(cue in text for cue in HISTORIC_CUES):
        score -= 2
    return score


def question_guided_strategy(observation):
    """Worker 1: latest user answer immediately following a target question."""
    messages = observation["messages"]
    field = observation["field"]
    best = None
    for position in range(1, len(messages)):
        previous, current = messages[position - 1], messages[position]
        if previous.get("role") != "assistant" or current.get("role") != "user":
            continue
        if question_score(normalized(previous), field) >= 3:
            best = position + 1
    return best


def evidence_score(text, field):
    score = sum(2 for cue in ANSWER_CUES[field] if cue in text)
    score += sum(1 for cue in CURRENT_CUES if cue in text)
    score -= sum(2 for cue in HISTORIC_CUES if cue in text)
    if len(text.split()) <= 4 and any(cue in text for cue in ("спасибо", "до свидания", "всего доброго", "понятно")):
        score -= 3
    return score


def evidence_guided_strategy(observation):
    """Worker 2: latest explicit, current-scope customer statement."""
    field = observation["field"]
    best = None
    for index, message in enumerate(observation["messages"], 1):
        if message.get("role") != "user":
            continue
        if evidence_score(normalized(message), field) >= 2:
            best = index
    return best


def select_strategy(observation):
    """Choose solely from the supplied field and raw message observations."""
    field = observation.get("field")
    if field not in QUESTION_CUES:
        return baseline_strategy

    messages = observation.get("messages", [])
    for position in range(1, len(messages)):
        if messages[position - 1].get("role") == "assistant" and messages[position].get("role") == "user":
            if question_score(normalized(messages[position - 1]), field) >= 3:
                return question_guided_strategy

    if any(
        message.get("role") == "user"
        and any(cue in normalized(message) for cue in INTENT_CUES[field])
        and evidence_score(normalized(message), field) >= 2
        for message in messages
    ):
        return evidence_guided_strategy
    return baseline_strategy


def localize(observation):
    def is_valid_result(result):
        if result is None:
            return not any(message.get("role") == "user" for message in observation["messages"])
        return (
            isinstance(result, int)
            and not isinstance(result, bool)
            and 1 <= result <= len(observation["messages"])
            and observation["messages"][result - 1].get("role") == "user"
        )

    baseline_result = baseline_strategy(observation)
    strategy = select_strategy(observation)
    if strategy is baseline_strategy:
        return baseline_result
    candidate_result = strategy(observation)
    if not is_valid_result(candidate_result):
        candidate_result = baseline_result
    return candidate_result


for line in sys.stdin:
    observation = json.loads(line)
    print(json.dumps(localize(observation), ensure_ascii=False))
