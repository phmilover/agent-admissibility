"""Measure validation of injected numeric-field errors, including true but stale citations."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"model"))
from platform_contract import qualification_node

FIELDS = ("income","amount")
RUBLES = re.compile(r"(?<!\d)\d{1,3}(?:[ \u00a0]\d{3})+(?!\d)|(?<!\d)\d+(?!\d)")


def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def swapped(mapping):
    return {"income":mapping["amount"],"amount":mapping["income"]}


def variants(current, original, absent):
    values, sources = current["values"], current["sources"]
    yield "correct", values, sources
    yield "swap_keep_refs", swapped(values), sources
    yield "swap_both", swapped(values), swapped(sources)
    yield "absent", dict(values,income=absent), sources
    field = current["edit"]
    if field != "none":
        stale = {**values,field:original["values"][field]}
        assert stale != values
        yield "stale_keep_ref",stale,sources
        yield "stale_both",stale,{**sources,field:original["sources"][field]}


def main():
    directory = HERE.parent/"fixtures"
    keys = read(directory/"test-key.jsonl")
    originals = {(r["family"],r["order"],r["assignment"]):r for r in keys if r["edit"]=="none"}
    histories = {r["id"]:r["messages"] for r in read(directory/"test-blind.jsonl")}
    [tool] = qualification_node().tools
    audit, counts = [], defaultdict(Counter)
    for k in keys:
        history = histories[k["id"]]
        mentions = {i:{int("".join(m.group().split())) for m in RUBLES.finditer(msg["content"])}
                    for i,msg in enumerate(history,1) if msg["role"]=="user"}
        all_values = set.union(*mentions.values())
        original = originals[k["family"],k["order"],k["assignment"]]
        for kind,values,sources in variants(k,original,max(all_values)+1703):
            args = dict(product="Учебный пример",purpose="покупка",qualified=False,term="год",next_step="звонок",
                        **{f:str(values[f]) for f in FIELDS})
            update = tool.invoke(dict(type="tool_call",name=tool.name,id="synthetic",args=args)).update
            assert update["done"] and f"доход {values['income']}" in update["result"] and f"сумма {values['amount']}" in update["result"]
            alarms = dict(format=not all(v>0 for v in values.values()),
                          appears=not all(v in all_values for v in values.values()),
                          cited=not all(values[f] in mentions.get(sources[f],set()) for f in FIELDS))
            counts[kind]["n"]+=1
            counts[kind].update(alarms)
            audit.append(dict(id=k["id"],kind=kind,values=values,sources=sources,note=update["result"],alarms=alarms))
    (HERE/"rows.jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in audit))
    (HERE/"counts.json").write_text(json.dumps(counts,indent=2)+"\n")


if __name__=="__main__":
    main()
