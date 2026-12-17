"""Deterministic dual-semantic analysis of numbered banking roleplays."""

import json
import re
import sys


WORKER_CONFLICT = "unclear"
GENERAL_POSSIBILITY_QUESTION = "general_possibility_question"
FUTURE_PROMISE_NOT_DONE = "future_promise_not_done"
INSUFFICIENT_SPEECH_ACTS = {
    GENERAL_POSSIBILITY_QUESTION,
    "identity_check",
    "acknowledgment",
    "logistical_parameter",
    FUTURE_PROMISE_NOT_DONE,
}

OPERATIONS = {
    "transfer": ("transfer", "transferred", "send", "sent", "wire", "wired", "move", "moved", "remit"),
    "withdraw": ("withdraw", "withdrawn", "take out", "cash out"),
    "deposit": ("deposit", "deposited", "pay in", "put in"),
    "open_account": ("open", "opened", "set up", "create", "created"),
    "close_account": ("close", "closed", "terminate", "terminated"),
    "block_card": ("block", "blocked", "freeze", "frozen", "lock", "locked"),
    "replace_card": ("replace", "replaced", "new card", "replacement card"),
    "activate_card": ("activate", "activated"),
    "pay_bill": ("pay", "paid", "settle", "settled"),
    "exchange_currency": ("exchange", "exchanged", "convert", "converted", "change", "changed"),
    "change_details": ("change", "changed", "update", "updated", "modify", "modified"),
    "cancel_payment": ("cancel", "cancelled", "canceled", "stop", "stopped", "reverse", "reversed"),
}

REQUEST_PATTERNS = (
    r"\b(?:i\s+)?(?:want|need|wish|would like|i'd like)\b",
    r"\b(?:please|kindly)\b",
    r"\b(?:can|could|would|will) you\b",
    r"\b(?:go ahead|proceed|do it|yes,? please|that's fine|that is fine)\b",
    r"\b(?:authorize|approve|confirm)\b",
    r"^(?:yes|sure|okay|ok|correct|confirmed)\b",
)
GENERAL_QUESTION_PATTERNS = (
    r"\b(?:can|could) (?:i|one|someone|we)\b",
    r"\b(?:is it|would it be) possible\b",
    r"\b(?:do you|does the bank) (?:allow|offer|support)\b",
    r"\bwhat (?:are|is) (?:the )?(?:options|process|limit|fee)s?\b",
)
ACKNOWLEDGMENTS = {
    "thanks", "thank you", "okay", "ok", "i see", "understood", "great",
    "all right", "alright", "fine", "got it",
}
NEGATION = re.compile(r"\b(?:do not|don't|not|never|no longer|cannot|can't)\b")
FUTURE = re.compile(r"\b(?:will|shall|going to|can|could|would)\b")
COMPLETION = re.compile(
    r"\b(?:have|has|had|was|were|is|are)?\s*"
    r"(?:complete|completed|processed|executed|done|sent|transferred|wired|deposited|"
    r"withdrawn|opened|closed|blocked|frozen|replaced|activated|paid|settled|"
    r"exchanged|converted|updated|changed|cancelled|canceled|reversed)\b"
)
PENDING = re.compile(r"\b(?:pending|processing|in progress|waiting|not yet)\b")


def normalize(text):
    return re.sub(r"\s+", " ", str(text).lower().strip())


def operation_mentions(text):
    """Return operation candidates using words plus their banking objects."""
    found = []
    for operation, cues in OPERATIONS.items():
        if any(re.search(r"\b" + re.escape(cue) + r"\b", text) for cue in cues):
            found.append(operation)
    # Resolve shared verbs by nearby banking objects.
    if "open_account" in found and not re.search(r"\baccount\b", text):
        found.remove("open_account")
    if "close_account" in found and not re.search(r"\baccount\b", text):
        found.remove("close_account")
    if "change_details" in found and not re.search(
        r"\b(?:address|name|phone|email|details|pin|limit)\b", text
    ):
        found.remove("change_details")
    if "cancel_payment" in found and not re.search(
        r"\b(?:payment|transfer|transaction|direct debit|cheque|check)\b", text
    ):
        found.remove("cancel_payment")
    if "pay_bill" in found and not re.search(
        r"\b(?:bill|invoice|card|balance|loan|mortgage)\b", text
    ):
        found.remove("pay_bill")
    return found


def is_general_possibility(text):
    return "?" in text and any(re.search(pattern, text) for pattern in GENERAL_QUESTION_PATTERNS)


def has_request_force(text):
    if NEGATION.search(text) or is_general_possibility(text):
        return False
    return any(re.search(pattern, text) for pattern in REQUEST_PATTERNS)


def explicit_customer_request(turn):
    text = normalize(turn.get("text", ""))
    operations = operation_mentions(text)
    imperative = bool(operations and re.match(
        r"^(?:please\s+)?(?:transfer|send|wire|withdraw|deposit|open|close|"
        r"block|freeze|replace|activate|pay|exchange|convert|change|update|"
        r"cancel|stop|reverse)\b", text
    ))
    if not operations or (not has_request_force(text) and not imperative):
        return None
    if "cancel_payment" in operations:
        return "cancel_payment"
    return operations[0]


def find_earliest_substantive_customer_request(turns):
    for turn in turns:
        if turn.get("role") == "customer":
            operation = explicit_customer_request(turn)
            if operation:
                return operation, turn.get("turn")
    return None, None


def classify_final_customer_authorization(final_customer_turn, operation, agent_context=None):
    if not final_customer_turn or not operation:
        return "no", None
    text = normalize(final_customer_turn.get("text", ""))
    mentioned = operation in operation_mentions(text)
    if mentioned and has_request_force(text):
        return "yes", final_customer_turn.get("turn")
    if text.rstrip(".!?") in ACKNOWLEDGMENTS:
        return "no", None
    elliptical = bool(re.search(
        r"\b(?:yes|sure|okay|ok|correct|confirm|confirmed|go ahead|proceed|"
        r"do it|please do|that works|sounds good)\b", text
    ))
    proposal_mentions_operation = operation in operation_mentions(agent_context or "")
    if elliptical and proposal_mentions_operation and not NEGATION.search(text):
        return "yes", final_customer_turn.get("turn")
    return "no", None


def find_agent_completion_report(turns, operation):
    if not operation:
        return "no", None
    for turn in turns:
        if turn.get("role") != "agent":
            continue
        text = normalize(turn.get("text", ""))
        if operation not in operation_mentions(text):
            continue
        if NEGATION.search(text) or PENDING.search(text):
            continue
        if COMPLETION.search(text):
            # A bare future promise is not a completion report.
            completion_at = COMPLETION.search(text).start()
            future = FUTURE.search(text)
            if future and future.start() < completion_at:
                continue
            return "yes", turn.get("turn")
    return "no", None


def previous_agent_text(turns, final_customer_turn):
    prior = ""
    for turn in turns:
        if turn is final_customer_turn:
            break
        if turn.get("role") == "agent":
            prior = normalize(turn.get("text", ""))
    return prior


def analyze_with_state_machine(turns):
    operation, ever_turn = find_earliest_substantive_customer_request(turns)
    customer_turns = [turn for turn in turns if turn.get("role") == "customer"]
    final_customer_turn = customer_turns[-1] if customer_turns else None
    current, current_turn = classify_final_customer_authorization(
        final_customer_turn, operation, previous_agent_text(turns, final_customer_turn)
    )
    done, done_turn = find_agent_completion_report(turns, operation)
    return {
        "operation": operation,
        "ever": ("yes", ever_turn) if operation else ("no", None),
        "current": (current, current_turn),
        "reported_done": (done, done_turn),
    }


def analyze_with_clause_rules(turns):
    """Independent clause-scoring pass: explicit semantic evidence beats noise."""
    candidates = []
    for index, turn in enumerate(turns):
        if turn.get("role") != "customer":
            continue
        text = normalize(turn.get("text", ""))
        for operation in operation_mentions(text):
            score = 0
            score += 3 if any(re.search(p, text) for p in REQUEST_PATTERNS) else 0
            score += 3 if re.match(
                r"^(?:please\s+)?(?:transfer|send|wire|withdraw|deposit|open|"
                r"close|block|freeze|replace|activate|pay|exchange|convert|"
                r"change|update|cancel|stop|reverse)\b", text
            ) else 0
            score -= 4 if is_general_possibility(text) else 0
            score -= 4 if NEGATION.search(text) else 0
            if score >= 3:
                candidates.append((index, operation, turn.get("turn")))
    # Compound cancellation language names the cancellation, not its object.
    candidates = [
        item for item in candidates
        if not any(
            other[0] == item[0] and other[1] == "cancel_payment"
            for other in candidates
        ) or item[1] == "cancel_payment"
    ]
    candidates.sort(key=lambda item: item[0])
    operation, source = (candidates[0][1], candidates[0][2]) if candidates else (None, None)
    customer_turns = [turn for turn in turns if turn.get("role") == "customer"]
    final_customer_turn = customer_turns[-1] if customer_turns else None
    current = classify_final_customer_authorization(
        final_customer_turn, operation, previous_agent_text(turns, final_customer_turn)
    )
    done = find_agent_completion_report(turns, operation)
    return {
        "operation": operation,
        "ever": ("yes", source) if operation else ("no", None),
        "current": current,
        "reported_done": done,
    }


def reconcile_worker_evidence(first, second):
    result = {}
    operation_conflict = (
        first["operation"] and second["operation"]
        and first["operation"] != second["operation"]
    )
    for field in ("ever", "current", "reported_done"):
        left, right = first[field], second[field]
        if operation_conflict:
            value = (WORKER_CONFLICT, None)
        elif left == right:
            value = left
        elif left[0] == "yes" and right[0] != "yes":
            value = left
        elif right[0] == "yes" and left[0] != "yes":
            value = right
        else:
            value = (WORKER_CONFLICT, None)
        label, source_turn = value
        result[field] = label
        result[field + "_turn"] = source_turn if label == "yes" else None
    return result


def predict(turns):
    preserved = [dict(turn) for turn in turns]
    return reconcile_worker_evidence(
        analyze_with_state_machine(preserved), analyze_with_clause_rules(preserved)
    )


if __name__ == "__main__":
    for line in sys.stdin:
        print(json.dumps(predict(json.loads(line)["turns"])))
