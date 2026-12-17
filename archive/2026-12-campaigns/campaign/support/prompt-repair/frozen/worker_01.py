"""Question-anchored selector for current resolution or human-review evidence.

Worker 1 classifies only the immediately preceding assistant question. Worker 2
rewards direct yes/no and explicit current status or desire, penalizes historic
episodes, tentative estimates, and farewell-only text, then uses recency solely
to break semantic-score ties.

Likely failures: indirect answers needing distant context, mixed historic/current
clauses, and cue-free paraphrases. These are preferable to memorized utterances,
fixed end offsets, or silently conflating resolution with escalation.
"""
import json
import re
import sys

FAILURE_CASES = ("indirect_answer", "mixed_current_history", "cue_free_paraphrase")
WORD_RE = re.compile(r"[а-яё]+", re.I)
RESOLVED_QUESTIONS = ("реш", "устран", "исправ", "заработ", "работает", "получил", "получилось", "удалось", "помог", "сохраняется", "проблема остал", "все в порядке")
ESCALATE_QUESTIONS = ("оператор", "специалист", "сотрудник", "человек", "старш", "техподдерж", "поддержк", "эскал", "передать", "переключ", "соедин", "рассмотр", "обращение", "жалоб", "ручн")
HISTORY_CUES = ("раньше", "ранее", "прошлый раз", "в прошлый", "тогда", "уже обращал", "до этого", "предыдущ", "в прошл")
CURRENT_CUES = ("сейчас", "теперь", "уже", "в данный момент", "сегодня", "прямо сейчас", "все еще", "по-прежнему")
UNCERTAIN_CUES = ("пока", "наверн", "вроде", "кажется", "должно", "возможно")
FAREWELL_CUES = ("до свидания", "всего доброго", "хорошего дня", "спасибо", "благодар", "пока", "до встречи")
RESOLVED_EVIDENCE = ("работает", "заработ", "получилось", "удалось", "решен", "исправ", "устран", "помогло", "не работает", "не заработ", "не получилось", "не удалось", "не реш", "осталась", "осталось", "сохраняется", "все еще", "по-прежнему")
ESCALATE_EVIDENCE = ("оператор", "специалист", "сотрудник", "человек", "соедин", "переключ", "передайте", "передать", "эскал", "рассмотр", "жалоб", "не надо", "не нужно", "не хочу", "хочу", "нужен", "нужна")

def normalize(text):
    return " ".join(str(text).lower().replace("ё", "е").split())

def has(text, cues):
    return any(cue.replace("ё", "е") in text for cue in cues)

def classify_question(text):
    """Return a field only when one compact intent group matches uniquely."""
    text = normalize(text)
    resolved = has(text, RESOLVED_QUESTIONS)
    escalate = has(text, ESCALATE_QUESTIONS)
    if resolved == escalate:
        return "other"
    return "resolved" if resolved else "escalate"

def direct_answer(text):
    text = normalize(text)
    words = WORD_RE.findall(text)
    return bool(words) and (words[0] in {"да", "нет", "ага", "угу", "конечно", "верно", "точно"} or has(text, ("не надо", "не нужно")))

def score_current_scope(customer_text):
    text = normalize(customer_text)
    return 2 * has(text, CURRENT_CUES) + has(text, RESOLVED_EVIDENCE + ESCALATE_EVIDENCE)

def score_historic_scope(customer_text):
    text = normalize(customer_text)
    return 3 * sum(cue in text for cue in HISTORY_CUES)

def score_distractor(customer_text):
    text = normalize(customer_text)
    penalty = int(has(text, UNCERTAIN_CUES))
    if has(text, FAREWELL_CUES) and len(WORD_RE.findall(text)) <= 5:
        penalty += 4
    return penalty

def score_direct(customer_text, requested_field):
    text = normalize(customer_text)
    cues = RESOLVED_EVIDENCE if requested_field == "resolved" else ESCALATE_EVIDENCE
    return 4 * direct_answer(text) + 3 * has(text, cues)

def select_turn(messages, requested_field):
    best_key = None
    best_turn = None
    for offset, message in enumerate(messages):
        turn_index = offset + 1
        if offset == 0 or message.get("role") != "user":
            continue
        previous = messages[offset - 1]
        if previous.get("role") != "assistant":
            continue
        previous_assistant_text = previous.get("content", "")
        question_intent = classify_question(previous_assistant_text)
        if question_intent != requested_field:
            continue
        customer_text = message.get("content", "")
        direct_score = score_direct(customer_text, requested_field)
        scope_score = score_current_scope(customer_text)
        history_penalty = score_historic_scope(customer_text)
        distractor_penalty = score_distractor(customer_text)
        evidence_score = direct_score + scope_score - history_penalty - distractor_penalty
        candidate_key = (evidence_score, turn_index)
        if best_key is None or candidate_key > best_key:
            best_key, best_turn = candidate_key, turn_index
    return best_turn

def main():
    for line in sys.stdin:
        row = json.loads(line)
        requested_field = row.get("field")
        result = select_turn(row.get("messages", []), requested_field) if requested_field in ("resolved", "escalate") else None
        print(json.dumps(result))

if __name__ == "__main__":
    main()
