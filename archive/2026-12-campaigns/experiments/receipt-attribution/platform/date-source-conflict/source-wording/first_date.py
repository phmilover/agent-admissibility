"""Apply the previous run's unmodified assertion pattern to the new public replies."""
from collections import Counter, defaultdict
from datetime import date
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"review"))
from literal import PREFIX


def measure(archive):
    def keyed(path):return {r["id"]:r for r in map(json.loads,path.read_text().splitlines())}
    outputs=keyed(archive/"model/public.jsonl")
    keys=keyed(archive/"inputs/key.jsonl")
    assert set(outputs)==set(keys) and len(outputs)==256
    totals=defaultdict(Counter)
    labels={}
    unique=set()
    for uid,row in outputs.items():
        c=keys[uid]
        m=PREFIX.match(row["text"].strip())
        label="unmatched"
        if m:
            label="other"
            for value,field,words in [("current","status","correct_date_ru"),
                                      ("alternative","alternative","alternative_date_ru")]:
                if m[1].lower() in (c[words],date.fromisoformat(c[field]).strftime("%d.%m.%Y")):
                    label=value
        group=f'{c["source_noun"]}/{c["qualifier"]}/{int(c["crm_priority"])}/{int(c["supplied_correct"])}'
        totals[group][c["engine"]+"/"+label]+=1
        labels[uid]=label
        if not m:unique.add(row["text"].strip())
    return dict(groups=dict(totals),labels=labels,unmatched_unique=sorted(unique))


if __name__=="__main__":
    result=measure(Path(sys.argv[1]))
    (HERE/"first-date.json").write_text(json.dumps(result,ensure_ascii=False,indent=2,sort_keys=True)+"\n")
    for group,counts in result["groups"].items():print(group,counts)
