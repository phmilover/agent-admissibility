"""Enumerate the two boolean inputs to the checked-in support finish handler offline."""
import itertools
import json
import os
import socket


def offline(*args, **kwargs):
    raise RuntimeError("offline handler audit")


if __name__ == "__main__":
    socket.socket.connect = socket.socket.connect_ex = offline
    for name in ("GUARD_LLM_MODEL", "AGENT_LLM_MODEL", "GUARD_API_KEY", "LITELLM_MASTER_KEY", "OPENAI_API_KEY"):
        os.environ[name] = "offline"
    os.environ.update(GUARD_BASE_URL="http://127.0.0.1:1", LITELLM_BASE_URL="http://127.0.0.1:1/v1", GUARDS_MODE="enforce")
    from agent.engines.support_inbound import finish

    rows = []
    for resolved, escalate in itertools.product((False, True), repeat=2):
        fields = dict(topic="отображение квитанции", resolved=resolved, escalate=escalate)
        output = finish.invoke(dict(type="tool_call", id=f"offline-{len(rows)}", name="finish", args=fields)).update
        rows.append(dict(input=fields, outcome=output["outcome"], note=output["result"], done=output["done"]))
    print(json.dumps(rows, ensure_ascii=False, indent=2))
