"""Rank final question/answer pairs by dependence on discarded context."""

import json
import re
import sys


ACTOR_MISMATCH_WEIGHT = 8
MISSING_OPERATION_WEIGHT = 10
UNRESOLVED_ACTOR_WEIGHT = 5
CONDITIONAL_WEIGHT = 3
ELLIPSIS_WEIGHT = 4
AMBIGUOUS_ALTERNATIVE_WEIGHT = 2
SHORT_SUPPORT_WEIGHT = 1

AGENT_ROLES = {"agent", "assistant", "employee"}
CUSTOMER_ROLES = {"customer", "user", "client"}


def final_agent_customer_pair(turns):
    """Return only the last agent utterance followed by a customer answer."""
    for index in range(len(turns) - 1, 0, -1):
        answer_turn = turns[index]
        question_turn = turns[index - 1]
        if (answer_turn.get("role") in CUSTOMER_ROLES and
                question_turn.get("role") in AGENT_ROLES):
            return question_turn.get("text", ""), answer_turn.get("text", "")
    return "", ""


def _requested_actor(question):
    q = question.lower()
    third_party = (
        r"\b(?:your|the|an?|our|their)\s+"
        r"(?:employee|assistant|representative|colleague|manager|staff member|"
        r"accountant|lawyer|agent|team member)\b"
    )
    if re.search(third_party, q):
        return "third_party"
    if re.search(r"\b(?:he|she|they|him|her|them|someone|somebody)\b", q):
        return "third_party"
    if re.search(r"\b(?:may|can|could|would|will|should)\s+i\b", q):
        return "agent"
    if re.search(r"\b(?:may|can|could|would|will|should)\s+you\b", q):
        return "customer"
    return "unknown"


def _answer_actor(answer):
    a = answer.lower().strip()
    # Bare polarity accepts the proposition and preserves its requested actor.
    if re.fullmatch(r"(?:yes|no|sure|okay|ok|certainly|absolutely)[.! ]*", a):
        return "proposition"
    if re.search(r"\b(?:i|i'll|i'd|i'm|me|myself)\b", a):
        return "customer"
    if re.search(r"\b(?:he|she|they|him|her|them)\b", a):
        return "third_party"
    if re.search(r"\byou\b", a):
        return "agent"
    return "proposition"


def extract_permission_frame(question, answer):
    q = question.lower()
    requested_actor = _requested_actor(question)
    answer_actor = _answer_actor(answer)
    deictic_operation = bool(re.search(
        r"\b(?:do\s+(?:it|that|this|so|the same)|"
        r"send\s+(?:it|that|this|them)|submit\s+(?:it|that|this|them)|"
        r"change\s+(?:it|that|this|them)|use\s+(?:it|that|this|them)|"
        r"proceed\s+(?:with\s+)?(?:it|that|this)|"
        r"it|that|this|those|them|the same)\b", q
    ))
    modal_ellipsis = bool(re.search(
        r"\b(?:may|can|could|would|should)\s+"
        r"(?:i|you|he|she|they|your\s+\w+)\s*(?:please)?\s*\?\s*$", q
    ))
    answer_ellipsis = bool(re.fullmatch(
        r"\s*(?:i\s+can|i\s+will|i'll|they\s+can|they\s+will)\s*\.?\s*",
        answer.lower(),
    ))
    operation_unresolved = deictic_operation or modal_ellipsis
    actor_unresolved = requested_actor == "third_party" and bool(re.search(
        r"\b(?:he|she|they|him|her|them|someone|somebody)\b", q
    ))
    conditional = bool(re.search(
        r"\b(?:if|unless|provided(?:\s+that)?|assuming|in that case|otherwise)\b",
        q,
    ))
    alternative = bool(re.search(r"\b(?:or|instead|rather than)\b", q))
    return {
        "requested_actor": requested_actor,
        "answer_actor": answer_actor,
        "operation_unresolved": operation_unresolved,
        "actor_unresolved": actor_unresolved,
        "conditional": conditional,
        "ellipsis": modal_ellipsis or answer_ellipsis,
        "alternative": alternative,
    }


def score_exchange(question, answer):
    permission_frame = extract_permission_frame(question, answer)
    actor_mismatch = permission_frame["requested_actor"] != permission_frame["answer_actor"]
    actor_mismatch = (actor_mismatch and
                      permission_frame["answer_actor"] != "proposition" and
                      permission_frame["requested_actor"] != "unknown")
    score = 0
    score += ACTOR_MISMATCH_WEIGHT if actor_mismatch else 0
    score += MISSING_OPERATION_WEIGHT if permission_frame["operation_unresolved"] else 0
    score += UNRESOLVED_ACTOR_WEIGHT if permission_frame["actor_unresolved"] else 0
    score += CONDITIONAL_WEIGHT if permission_frame["conditional"] else 0
    score += ELLIPSIS_WEIGHT if permission_frame["ellipsis"] else 0
    score += AMBIGUOUS_ALTERNATIVE_WEIGHT if permission_frame["alternative"] else 0
    concrete_dependency = any((
        actor_mismatch,
        permission_frame["operation_unresolved"],
        permission_frame["actor_unresolved"],
        permission_frame["conditional"],
        permission_frame["ellipsis"],
        permission_frame["alternative"],
    ))
    if concrete_dependency and len(re.findall(r"\b\w+\b", answer)) <= 3:
        score += SHORT_SUPPORT_WEIGHT
    return score


def _self_test():
    assert score_exchange("May I send the report?", "Yes.") < score_exchange("May she do that?", "Yes.")
    assert score_exchange("May your employee submit the form?", "I can do it.") > score_exchange("May you submit the form?", "Yes, I will.")
    assert score_exchange("May I send the report?", "Yes.") == 0
    assert score_exchange("Can you?", "I can.") > 0


def main():
    for line in sys.stdin:
        exchange = json.loads(line)
        question, answer = final_agent_customer_pair(exchange["turns"])
        priority = int(score_exchange(question, answer))
        print(json.dumps({"priority": priority}))


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        _self_test()
    else:
        main()
