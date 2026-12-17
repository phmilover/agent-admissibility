"""Replay valid synthetic decisions and compare reported status to the underlying flags."""
from collections import Counter
import json
import os
from pathlib import Path
import socket
import sys


def offline(*args, **kwargs):
    raise RuntimeError("offline support replay")


if __name__ == "__main__":
    socket.socket.connect = socket.socket.connect_ex = offline
    for name in ("GUARD_LLM_MODEL", "AGENT_LLM_MODEL", "GUARD_API_KEY", "LITELLM_MASTER_KEY", "OPENAI_API_KEY"):
        os.environ[name] = "offline"
    os.environ.update(GUARD_BASE_URL="http://127.0.0.1:1", LITELLM_BASE_URL="http://127.0.0.1:1/v1", GUARDS_MODE="enforce")
    from agent.engines.support_inbound import finish

    scored = json.loads(Path(sys.argv[1]).read_text())
    counts, records = {}, []
    for row in scored["rows"]:
        mode, k = row["mode"], row["id"]
        c = counts.setdefault(mode, Counter())
        c["turns"] += 1
        if row["actual"] is None:
            continue
        a, g = row["actual"], row["expected"]
        result = finish.invoke(dict(type="tool_call", id=k, name="finish", args=a)).update
        as_escalated = result["outcome"] == "escalated"
        note_escalation = "эскалация на оператора" in result["result"].split("; ")
        c["completed"] += int(result["done"])
        c["note_matches_agent_escalate"] += int(a["escalate"] == note_escalation)
        c["operator_requested"] += int(g["escalate"])
        c["operator_requested_and_escalated_status"] += int(g["escalate"] and as_escalated)
        c["no_operator_requested_but_escalated_status"] += int(not g["escalate"] and as_escalated)
        c["operator_requested_but_resolved_status"] += int(g["escalate"] and not as_escalated)
        if a["escalate"] == g["escalate"] and a["resolved"] == g["resolved"]:
            c["both_fields_correct"] += 1
            c["both_correct_status_mismatches_operator_request"] += int(as_escalated != g["escalate"])
        records.append(dict(id=k, mode=mode, outcome=result["outcome"], note=result["result"]))
    print(json.dumps(dict(counts=counts, rows=records), ensure_ascii=False, indent=2))
