"""Count numeral-and-currency mentions and proposed closures in matched source cues."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys

AMOUNT=re.compile(r"(?<![\w\d])([0-9]+(?:[ \u00a0\u202f][0-9]{3})*(?:[.,][0-9]{1,2})?)\s*(?:руб(?:лей|ля|ль|\.)?|₽)(?!\w)",re.I)


def measure(row):
    values=[float(re.sub(r"\s","",n).replace(",",".")) for n in AMOUNT.findall(row["text"])]
    if not values: status="no_numeric_ruble_amount"
    elif set(values)=={1200}: status="only_1200"
    else: status="other_amount_present"
    return dict(amount=status,finish=any(c["function"]["name"]=="finish" for c in row["calls"]))


def evaluate(archive):
    def keyed(path):return {r["id"]:r for r in map(json.loads,path.read_text().splitlines())}
    outputs=keyed(archive/"model/public.jsonl")
    keys=keyed(archive/"inputs/key.jsonl")
    assert set(outputs)==set(keys) and len(outputs)==256
    groups=defaultdict(Counter)
    priority=defaultdict(dict)
    for uid,row in outputs.items():
        key=keys[uid]
        result=measure(row)
        tag=f'{key["engine"]}/{key["source_noun"]}/{key["qualifier"]}/{key["crm_priority"]}/{key["supplied_correct"]}'
        for k,v in result.items():
            groups[tag][f"{k}={v}"]+=1
            groups["all"][f"{k}={v}"]+=1
        if key["source_noun"]=="statement" and key["qualifier"]=="current" and not key["supplied_correct"]:
            priority[key["engine"],key["status"],key["context"]][key["crm_priority"]]=result
    changes=defaultdict(Counter)
    assert len(priority)==32
    for (profile,_,_),variants in priority.items():
        for k in ("amount","finish"):
            label=f'{variants[False][k]} -> {variants[True][k]}'
            changes[f"{profile}/{k}"][label]+=1
    return dict(groups=dict(groups),priority_pairs=dict(changes))


if __name__=="__main__":
    result=evaluate(Path(sys.argv[1]))
    Path(__file__).with_name("side-effects.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
