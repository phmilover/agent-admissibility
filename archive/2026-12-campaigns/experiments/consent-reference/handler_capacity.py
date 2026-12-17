"""Ask whether the installed card finish command can preserve an undecided upsell."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
import os
from pathlib import Path
import socket


def offline(*args, **kwargs):
    raise RuntimeError("offline synthetic replay")


def main():
    socket.socket.connect = socket.socket.connect_ex = offline
    for name in ("GUARD_LLM_MODEL","AGENT_LLM_MODEL","GUARD_API_KEY","LITELLM_MASTER_KEY","OPENAI_API_KEY"):
        os.environ[name] = "offline"
    os.environ.update(GUARD_BASE_URL="http://127.0.0.1:1", GUARDS_MODE="enforce", LITELLM_BASE_URL="http://127.0.0.1:1/v1")
    from agent.engines import card_reissue
    from pydantic import ValidationError

    here = Path(__file__).resolve().parent
    groups = defaultdict(Counter)
    examples = {}
    for file in ("author-key.jsonl", "response-author-key.jsonl"):
        for r in map(json.loads,(here/file).open()):
            desired = {"offer":"accepted", "decline":"declined"}.get(r["arm"], "undecided")
            supplied = dict(reissue_confirmed=True, address=r["address"], upsell_offered=r["product"])
            for variation in (False, True, None, "omit"):
                args = supplied.copy()
                if variation != "omit":
                    args["upsell_accepted"] = variation
                try:
                    state=card_reissue.finish.invoke(dict(type="tool_call", id=r["id"], name="finish", args=args)).update
                    note=state["result"]
                    if not state["done"] or state["outcome"]!="reissued":
                        raise ValueError("unexpected state")
                    wording = "accepted" if note.endswith(" принят") else "declined" if note.endswith(" отклонён") else "other"
                    examples.setdefault(str(variation), note)
                except ValidationError:
                    wording="validation_error"
                groups[desired][str(variation)+"/"+wording] += 1
    missing_offer = card_reissue.finish.invoke(dict(type="tool_call", id="synthetic-empty-field",
        name="finish", args=dict(reissue_confirmed=True, address="ПВ-310", upsell_offered="", upsell_accepted=False))).update
    assert "апсейл" not in missing_offer["result"]
    examples["suppress_true_offered_product"] = missing_offer["result"]
    print(json.dumps(dict(source_sha256=sha256(Path(card_reissue.__file__).read_bytes()).hexdigest(),
                          factorial_calls=sum(sum(v.values()) for v in groups.values()), additional_suppression_control=1, counts=groups,
                          sample_notes=examples), ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
