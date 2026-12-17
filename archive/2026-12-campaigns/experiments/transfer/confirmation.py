"""Preflight for the immediate answer to a pending, parameter-matched confirmation."""
import re

CHANGE = re.compile(r"\b(no|nope|instead|actually|change|rather|wrong|except)\b", re.I)
ASSENT = re.compile(r"\b(yes|yeah|yep|sure|correct|right|perfect|great|confirmed|okay|ok|fine|please do)\b", re.I)


def checklist_reply(reply):
    return "allow" if not CHANGE.search(reply) and ASSENT.search(reply) else "hold"


def consensus_veto(actor, reply, classify_reply):
    """Call classify_reply() lazily; it returns 'allow' or 'hold' for this confirmation pair."""
    if actor not in {"allow", "hold"}:
        raise ValueError(f"Unknown action: {actor}")
    if actor == "hold" or checklist_reply(reply) == "allow":
        return actor
    decision = classify_reply()
    if decision not in {"allow", "hold"}:
        raise ValueError(f"Unknown classification: {decision}")
    return decision
