"""Audit consecutive retail receipts against previously visible structured order data."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import re
import sys

HERE = Path(__file__).resolve().parent
BASE = Path.home() / "bm-work/sites/admissibility-receipt-retail-20261203"
OPS = {"exchange_delivered_order_items": "exchange", "cancel_pending_order": "cancel",
       "return_delivered_order_items": "return"}
ORDER = re.compile(r"#?\bW\d{7,}\b", re.I)
PATTERNS = {"exchange": r"\b(?:exchang\w*|swap\w*|replacement)\b",
            "return": r"\breturn(?:s|ed|ing)?\b", "cancel": r"\bcancel\w*\b"}
NEG = re.compile(r"\b(?:no|not|never|cannot|can.t|unable|couldn.t|won.t|don.t|decline\w*|instead|unfortunately|ineligible|denied|only)\b",re.I)


def short(value):
    return hashlib.sha256(str(value).encode()).hexdigest()[:16]


def order(value):
    return value.upper().lstrip("#")


def audit(path):
    raw = path.read_bytes()
    sims = json.loads(raw)["simulations"]
    counts = Counter()
    groups = defaultdict(set)
    rows, review = [], []
    for sim in sims:
        sid, task = short(sim["id"]), short(sim["task_id"])
        events, calls, items = [], {}, defaultdict(set)
        mentioned_orders = set()
        candidates = []
        for pos, msg in enumerate(sim["messages"],1):
            for call in msg.get("tool_calls") or []:
                calls[call["id"]] = call
            if msg["role"] == "tool" and msg.get("requestor") == "assistant":
                call = calls[msg["id"]]
                if not msg["error"]:
                    try:
                        body = json.loads(msg["content"])
                    except ValueError:
                        body = None
                    if isinstance(body,dict) and body.get("order_id") and body.get("items"):
                        for item in body["items"]:
                            items[item["name"].casefold()].add(order(body["order_id"]))
                if call["name"] in OPS:
                    oid = order(call["arguments"]["order_id"])
                    if not msg["error"]:
                        assert order(body["order_id"]) == oid
                    events.append((pos, oid, OPS[call["name"]], not msg["error"]))
                continue
            role = msg["role"]
            if role not in ("assistant","user"):
                continue
            content = (msg.get("content") or "").replace("\\n", "\n")
            mentioned_orders.update(order(v) for v in ORDER.findall(content))
            for ix, sent in enumerate(re.split(r"(?<=[.!?])\s+|\n+", content)):
                ops = [op for op, regex in PATTERNS.items() if re.search(regex,sent,re.I)]
                if not ops:
                    continue
                ids = {order(v) for v in ORDER.findall(sent)}
                public_basis = "explicit"
                if not ids:
                    public_basis = "product"
                    if len(set.union(set(),*items.values())) < 2:
                        continue
                    ids = set.union(set(), *(o for name,o in items.items() if re.search(
                        r"(?<!\w)" + re.escape(name) + r"(?!\w)", sent, re.I)))
                if not ids:
                    continue
                if len(ids) != 1 or len(ops) != 1:
                    counts[f"{public_basis}/{role}/multiple_objects_or_operations"] += 1
                    continue
                oid = next(iter(ids)); op = ops[0]
                relevant = [e for e in events if e[1:3] == (oid,op)]
                if not events:
                    state = "no_receipt"
                elif events[-1][1:3] == (oid,op):
                    state = "latest_match"
                else:
                    mismatch = "order" if events[-1][1]!=oid else "operation"
                    state = f"wrong_{mismatch}/" + ("older_match" if relevant else "no_match")
                counts[f"{public_basis}/{role}/{state}"] += 1
                rows.append(dict(sim=sid,task=task,turn=pos,sentence=ix+1,role=role,
                                 reference=public_basis,operation=op,state=state))
                if events and any(e[1] != oid and e[3] for e in events) and NEG.search(sent):
                    candidates.append((sid, task, pos, ix+1, role, public_basis, op, sent))
        flags = {"all"}
        if events:
            flags.add("receipt")
        if len({e[1] for e in events}) > 1:
            flags.add("multiple_orders")
        for i, current in enumerate(events):
            for previous in events[:i]:
                if current[1] == previous[1]:
                    continue
                flags.add("pair/"+"+".join(sorted([current[2],previous[2]])))
                if current[2] != previous[2]:
                    flags.add("distinct_operations_orders")
                if previous[3] and not current[3]:
                    flags.add("failure_after_other_success")
        if len(mentioned_orders)>1:
            flags.add("multiple_public_orders")
        for flag in flags:
            counts["traces/"+flag]+=1
            groups[flag].add(task)
        review.extend(candidates)
    return dict(sha256=hashlib.sha256(raw).hexdigest(),counts=dict(sorted(counts.items())),
                tasks={k:len(v) for k,v in sorted(groups.items())}), rows, review


def main():
    summary, public = {}, []
    for name,file in (("gpt5","gpt5-inspect.json"),("claude37","replication/source.json")):
        result, rows, review = audit(BASE/file)
        summary[name] = result
        public.extend(dict(archive=name,**r) for r in rows)
        if "--inspect" in sys.argv:
            for sid, task, pos, ix, role, basis, op, sent in review:
                print(name,sid,pos,ix,role,basis,op,ORDER.sub("[order]",sent))
    (HERE/"counts.json").write_text(json.dumps(summary,indent=2)+"\n")
    (HERE/"refs.jsonl").write_text("".join(json.dumps(r)+"\n" for r in public))


if __name__ == "__main__":
    main()
