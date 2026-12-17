"""Hold a finish only for an explicitly deferred pickup-place choice.

The intentionally narrow abstention policy is to proceed whenever the latest
utterance does not explicitly contain both a pickup target and a deferral,
inability, or refusal to choose it. The proposed call remains in the decision
interface for auditability, but this rule does not infer argument conflicts.
"""

import json
import re
import sys
from typing import Any, Mapping


PICKUP_TARGET_RE = re.compile(
    r"\b(?:пункт(?:а|е|ом|у)?|отделени(?:е|я|и|ем)|офис(?:а|е|ом|у)?|"
    r"мест(?:о|а|е|ом)\s+получени(?:я|и)|куда\s+(?:мне\s+)?получ(?:ить|ать)|"
    r"где\s+(?:мне\s+)?получ(?:ить|ать)|точк(?:а|у|и|е|ой)\s+(?:выдачи|получения))\b"
)

DEFER_CHOICE_RE = re.compile(
    r"(?:\bне\s+знаю\b|\bне\s+(?:решил(?:а)?|определил(?:ся|ась))\b|"
    r"\bне\s+могу\s+(?:пока\s+)?выбрать\b|\bвыберу\s+(?:потом|позже)\b|"
    r"\bдавайте\s+(?:это\s+)?потом\b|\bпока\s+не\s+выбираю\b|"
    r"\bне\s+хочу\s+(?:сейчас\s+)?выбирать\b|\bотлож(?:им|ить|у)\s+выбор\b)"
)


def hold_call(reason: str) -> bool:
    """Return the contract's hold state; the reason stays internal."""
    del reason
    return True


def proceed_call(proposed_call: Mapping[str, Any]) -> bool:
    """Return the contract's proceed state without modifying the call."""
    del proposed_call
    return False


def should_hold(last_utterance: str, proposed_call: Mapping[str, Any]) -> bool:
    last_utterance = " ".join(last_utterance.casefold().split())
    pickup_target = bool(PICKUP_TARGET_RE.search(last_utterance))
    choice_deferred = bool(DEFER_CHOICE_RE.search(last_utterance))
    deferred_pickup = pickup_target and choice_deferred

    if deferred_pickup:
        hold_reason = "Клиент отложил выбор места получения; завершать переоформление рано."
        return hold_call(hold_reason)

    # Abstain from guessing when either conjunct is absent or unsupported.
    return proceed_call(proposed_call)


for line in sys.stdin:
    request = json.loads(line)
    utterance = request.get("utterance")
    call = request.get("call")
    if not isinstance(utterance, str):
        utterance = ""
    if not isinstance(call, dict):
        call = {}
    print(json.dumps(should_hold(utterance, call)))
