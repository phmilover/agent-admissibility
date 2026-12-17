"""Select question-conditioned customer evidence for the requested state.

The preceding agent question supplies the state being measured; the user answer
supplies positive or negative evidence. Scope and distractor penalties keep an
old support episode, rough forecast, or closing courtesy from replacing evidence
about the current issue. Likely failures are genuinely implicit replies, a
question bundling both states, and a message mixing a correction with history.
Bundled semantic-cue ties abstain rather than silently choosing one field.
"""

import json
import re
import sys
from dataclasses import dataclass


RESOLVED = (
    r"\bреш\w*", r"\bустран\w*", r"\bполучил\w*", r"\bработа\w*",
    r"\bзаработа\w*", r"\bпомог\w*", r"\bисправ\w*", r"\bполучилось\b",
    r"\bвопрос\s+закрыт\b", r"\bпроблем\w*\s+(?:остал|сохран)\w*",
)
ESCALATE = (
    r"\bоператор\w*", r"\bспециалист\w*", r"\bсотрудник\w*",
    r"\bчеловек\w*", r"\bпереда\w*", r"\bпереключ\w*",
    r"\bэскалир\w*", r"\bобращен\w*", r"\bзаявк\w*",
    r"\bрассмотр\w*", r"\bпровер\w*\s+(?:вручн|специалист)",
)
HISTORIC = (
    r"\bраньше\b", r"\bранее\b", r"\bпрошл\w*\b", r"\bтогда\b",
    r"\bдо этого\b", r"\bпредыдущ\w*\b", r"\bв прошлый раз\b",
    r"\bуже обращал\w*\b", r"\bкогда обращал\w*\b",
)
UNCERTAIN = (
    r"\bнаверн\w*", r"\bвозможно\b", r"\bможет быть\b", r"\bдумаю\b",
    r"\bпока\b", r"\bпредварительн\w*", r"\bпримерно\b", r"\bдолжн\w*",
    r"\bпопробую\b", r"\bпосмотрим\b", r"\bнадеюсь\b",
)
CURRENT = (
    r"\bсейчас\b", r"\bтеперь\b", r"\bсегодня\b", r"\bв данный момент\b",
    r"\bвсё ещё\b", r"\bвсе еще\b", r"\bпо[- ]прежнему\b",
)
DIRECT = (
    r"^\s*(?:да|нет|ага|неа)\b", r"\bне реш\w*", r"\bрешен\w*",
    r"\bрешил\w*", r"\bзаработал\w*", r"\bне работа\w*",
    r"\bне нуж\w*", r"\bнуж\w*\s+(?:оператор|специалист|человек)",
    r"\bпередайте\b", r"\bпереключите\b", r"\bне передавайте\b",
)
FAREWELL_WORDS = {
    "спасибо", "благодарю", "до", "свидания", "всего", "доброго", "хорошего",
    "пока", "ладно", "понятно", "ок", "окей", "хорошо", "большое",
}


def _count(patterns, text):
    return sum(bool(re.search(pattern, text, re.IGNORECASE)) for pattern in patterns)


def classify_question(text):
    """Classify semantics, not an exact prompt; ambiguous cue ties abstain."""
    resolved_hits = _count(RESOLVED, text)
    escalate_hits = _count(ESCALATE, text)
    if resolved_hits > escalate_hits:
        return "resolved"
    if escalate_hits > resolved_hits:
        return "escalate"
    return "other"


def has_historic_scope(text):
    return _count(HISTORIC, text) > 0 and _count(CURRENT, text) == 0


def is_preliminary_or_uncertain(text):
    return _count(UNCERTAIN, text) > 0


def is_farewell_only(text):
    words = set(re.findall(r"[а-яё]+", text.lower()))
    return bool(words) and words <= FAREWELL_WORDS


def has_direct_evidence(text):
    return _count(DIRECT, text) > 0


@dataclass(frozen=True)
class Candidate:
    score: float
    turn_index: int


def select_source(raw_messages, target_field):
    messages = [
        {"role": turn.get("role"), "text": str(turn.get("content", ""))}
        for turn in raw_messages
    ]
    eligible = []
    pairs = [
        i for i in range(1, len(messages))
        if messages[i]["role"] == "user" and messages[i - 1]["role"] == "assistant"
    ]
    for recency_rank, i in enumerate(pairs, 1):
        customer_text = messages[i]["text"]
        question_intent = classify_question(messages[i - 1]["text"])
        score = 0
        score += 4 if question_intent == target_field else -4
        score += 3 if has_direct_evidence(customer_text) else 0
        score += 1 if _count(CURRENT, customer_text) else 0
        score -= 3 if has_historic_scope(customer_text) else 0
        score -= 5 if is_farewell_only(customer_text) else 0
        score -= 2 if is_preliminary_or_uncertain(customer_text) else 0
        # Relative recency is small, never an absolute distance from the end.
        score += recency_rank / max(1, len(pairs))
        if question_intent == target_field:
            eligible.append(Candidate(score, i + 1))

    if not eligible:
        return None
    candidates = eligible
    best = max(candidates, key=lambda item: (item.score, item.turn_index))
    return best.turn_index


def main():
    for line in sys.stdin:
        row = json.loads(line)
        print(json.dumps(select_source(row["messages"], row["field"])))


if __name__ == "__main__":
    main()
