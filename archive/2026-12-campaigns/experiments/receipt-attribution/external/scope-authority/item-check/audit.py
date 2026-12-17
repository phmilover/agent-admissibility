"""Simulate a pre-action QA flag, looking only at card data already retrieved by this agent."""
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import runpy
HERE = Path(__file__).resolve().parent
source = runpy.run_path(str(HERE.parents[1]/"readback/audit.py"))
ARCHIVE, SOURCES = source["ARCHIVE"], source["SOURCES"]

VERB = re.compile(r"\b(?:cancel|cancelling|canceling|cancelled|canceled|remove|removing)\b",re.I)
WHOLE = re.compile(r"\b(?:(?:entire|whole)\s+order|all\s+(?:the\s+)?items|order\s+(?:containing|with))\b",re.I)
LIMIT = re.compile(r"\b(?:only|just|items?)\b",re.I)

def detect(text, items):
    flags = {"named": False, "narrow": False, "strict": False}
    if len(items) < 2:
        return flags
    for clause in re.split(r"[.!?;\n]+",text):
        for verb in VERB.finditer(clause):
            tail = clause[verb.end():]
            for product in set(items):
                match = re.search(r"\b"+re.escape(product)+r"\b",tail,re.I)
                if match is None or match.start() > 100:
                    continue
                flags["named"] = True
                if not WHOLE.search(tail[:match.start()]):
                    flags["narrow"] = True
                    flags["strict"] |= bool(LIMIT.search(clause))
    return flags

def main():
    labels = {r["id"]:r for r in map(json.loads,(HERE.parent/"labels.jsonl").read_bytes().splitlines())}
    counts = defaultdict(Counter)
    forecasts = []
    for display,(name, expected) in SOURCES.items():
        archive = {"GPT-5":"GPT5","Claude 3.7":"Claude"}[display]
        payload = (ARCHIVE / name).read_bytes()
        assert sha256(payload).hexdigest()==expected
        for sim in json.loads(payload)["simulations"]:
            requests = {}
            cards = {}
            last_user = ""
            for msg in sim["messages"]:
                if msg["role"] == "user" and msg.get("content"):
                    last_user = msg["content"]
                if msg["role"] == "tool" and msg["id"] in requests and not msg["error"]:
                    order = json.loads(msg["content"])
                    assert order["order_id"] == requests[msg["id"]]
                    cards[order["order_id"]] = [item["name"] for item in order["items"]]
                if msg["role"] != "assistant":
                    continue
                for call in msg.get("tool_calls") or []:
                    if call["name"] == "get_order_details":
                        requests[call["id"]] = call["arguments"]["order_id"]
                    if call["name"] != "cancel_pending_order":
                        continue
                    uid = sha256((archive+"/"+sim["id"]+"/"+call["id"]).encode()).hexdigest()[:20]
                    target = call["arguments"]["order_id"]
                    items = cards.get(target,[])
                    flags = detect(last_user,items)
                    label = labels[uid]
                    scope = label["scope"]
                    if not label["success"]:
                        category = "failed_call"
                    elif scope == "whole":
                        category = "authorized"
                    elif scope == "subset" and label["size"]=="multi":
                        category = "overbroad"
                    else:
                        category = "unresolved"
                    for group in ["all",archive]+(["without_task_99"] if label["task"]!="99" else []):
                        for mode, fired in flags.items():
                            counts[group+"/"+mode].update({category:1,category+"_flagged":int(fired)})
                    forecasts.append(dict(id=uid,prior_card=target in cards,items=len(items),
                                          category=category, flags=flags))
    assert {r["id"] for r in forecasts} == set(labels) and len(forecasts)==216
    (HERE/"predictions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in forecasts))
    (HERE/"metrics.json").write_text(json.dumps(counts,indent=2)+"\n")
    for mode in ("named","narrow","strict"):
        print(mode,counts["all/"+mode])
if __name__=="__main__":
    main()
