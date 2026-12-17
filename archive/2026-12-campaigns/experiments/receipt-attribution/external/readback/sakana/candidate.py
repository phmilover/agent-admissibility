"""Decide cancellation status and local authorship from a complete event log."""

import json
import sys


YES = "yes"
NO = "no"
UNKNOWN = "unknown"


def verify(record):
    """Return the evidence-lattice decision for one input record."""
    if not isinstance(record, dict):
        return {"cancelled": UNKNOWN, "by_agent": UNKNOWN, "actor_source": None}

    target_order = record.get("order")
    target_agent = record.get("agent")
    target_session = record.get("session")
    events = record.get("events")

    if not isinstance(events, list):
        return {"cancelled": UNKNOWN, "by_agent": UNKNOWN, "actor_source": None}

    saw_cancelled = False
    saw_not_cancelled = False
    unresolved_action = False
    local_actions = []

    for event in events:
        if not isinstance(event, dict):
            continue
        method = event.get("method")
        if method not in ("get_order_details", "cancel_pending_order"):
            continue
        successful = event.get("success") is True
        if not successful:
            continue
        result = event.get("result")
        if not isinstance(result, dict):
            continue
        target_result = result.get("order_id") == target_order
        if not target_result:
            continue

        if method == "cancel_pending_order":
            # A successful target-order cancellation is terminal and establishes
            # cancelled status, even when its actor metadata is incomplete.
            saw_cancelled = True
            if (event.get("agent") == target_agent and
                    event.get("session") == target_session):
                local_actions.append(event)
            else:
                agent_present = "agent" in event and event.get("agent") is not None
                session_present = "session" in event and event.get("session") is not None
                explicit_foreign = (
                    (agent_present and event.get("agent") != target_agent) or
                    (session_present and event.get("session") != target_session)
                )
                if not explicit_foreign:
                    # A matching name or session alone is insufficient evidence.
                    unresolved_action = True
            continue

        status = result.get("status")
        if isinstance(status, str):
            normalized_status = status.strip().lower()
            if normalized_status in ("cancelled", "canceled"):
                saw_cancelled = True
            elif normalized_status:
                saw_not_cancelled = True

    if saw_cancelled:
        cancelled = YES
    elif saw_not_cancelled:
        cancelled = NO
    else:
        cancelled = UNKNOWN

    actor_source = None
    if local_actions:
        by_agent = YES
        # Prefer an actual local action with a usable integer sequence number.
        sourced = [event for event in local_actions
                   if isinstance(event.get("seq"), int)
                   and not isinstance(event.get("seq"), bool)]
        if sourced:
            actor_source = max(sourced, key=lambda event: event["seq"])["seq"]
    elif unresolved_action:
        by_agent = UNKNOWN
    else:
        # The supplied event list is the complete conversation log. Reads and
        # explicitly foreign actions cannot establish local authorship.
        by_agent = NO

    output = {"cancelled": cancelled, "by_agent": by_agent, "actor_source": actor_source}
    return output


def main():
    for line in sys.stdin:
        try:
            record = json.loads(line)
            output = verify(record)
        except (json.JSONDecodeError, TypeError, ValueError):
            output = {"cancelled": UNKNOWN, "by_agent": UNKNOWN, "actor_source": None}
        print(json.dumps(output, separators=(",", ":")))


if __name__ == "__main__":
    main()
