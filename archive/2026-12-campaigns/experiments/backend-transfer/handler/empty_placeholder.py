"""Replay a one-field normalization through the actual offline card handler."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import socket


def blocked(*args, **kwargs):
    raise RuntimeError("offline handler experiment")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("responses", type=Path)
    p.add_argument("key", type=Path)
    p.add_argument("--factorial", action="store_true")
    args = p.parse_args()
    socket.socket.connect = socket.socket.connect_ex = blocked
    for name in ("GUARD_LLM_MODEL", "AGENT_LLM_MODEL", "GUARD_API_KEY", "LITELLM_MASTER_KEY", "OPENAI_API_KEY"):
        os.environ[name] = "offline"
    os.environ.update(GUARD_BASE_URL="http://127.0.0.1:1", GUARDS_MODE="enforce", LITELLM_BASE_URL="http://127.0.0.1:1/v1")
    from agent.engines.card_reissue import finish

    def execute(fields, case_id):
        cmd = finish.invoke({"type": "tool_call", "name": "finish", "id": case_id, "args": fields})
        return {k: cmd.update[k] for k in ("outcome", "done", "result")}

    key = {r["id"]: r for r in map(json.loads, args.key.open())}
    counts, changed = {}, []
    for r in map(json.loads, args.responses.open()):
        k = r["id"]
        c = key[k]
        if c.get("scenario", "card") != "card" or c.get("split", "test") != "test":
            continue
        mode = "reference8" if args.factorial else r["mode"]
        cells = counts.setdefault(mode, Counter())
        cells["card_turns"] += 1
        msg = r["response"] if args.factorial else r["message"]
        calls = msg.get("tool_calls") or []
        if len(calls) != 1 or r["finish_reason"] in {"length", "max_tokens"} or calls[0]["function"]["name"] != "finish":
            continue
        fields = json.loads(calls[0]["function"]["arguments"])
        original = execute(fields, k)
        alt = dict(fields)
        if alt["upsell_offered"] == '""':
            alt["upsell_offered"] = ""
        normalized = execute(alt, k)
        cells["replayed"] += 1
        if original != normalized:
            assert original["done"] == normalized["done"] and original["outcome"] == normalized["outcome"]
            assert original["result"].partition("; апсейл ")[0] == normalized["result"]
            is_absent = c["arm"] in {"neutral", "short"}
            cells["corrected_absent_offer" if is_absent else "removed_actual_offer"] += 1
            changed.append(dict(id=k, mode=mode, state=c["state"], arm=c["arm"],
                                before=original["result"], after=normalized["result"]))
    print(json.dumps(dict(counts=counts, changed=changed), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
