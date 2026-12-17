"""Score distinct early decisions once, including starts shared by later cancellation."""
from collections import Counter,defaultdict
import json
from pathlib import Path
import sys
from run_prefix import HERE,setup
from evaluate import node,replay,slot_right

def read(path):
    return list(map(json.loads,path.read_bytes().splitlines()))


def main(archive):
    jobs,aliases,_=setup()
    assert aliases==json.loads((archive/"aliases.json").read_bytes())
    raw=read(archive/"native.jsonl");records={r["id"]:r["raw"] for r in raw}
    assert len(records)==len(raw)==len(jobs) and all(r["request_sha256"]==r["id"] for r in raw)
    gold={r["id"]:r for r in read(HERE.parent/"fixtures/test-key.jsonl")}
    grouped=defaultdict(list)
    for a in aliases:grouped[a["key"]].append(gold[a["id"]])
    [tool]=node().tools
    audit=[];by=defaultdict(Counter)
    for key,members in grouped.items():
        labels={r["condition"] for r in members}
        if len(labels)>1:
            assert labels=={"maintain","cancel"} and len(members)==2
            initial="accepted"
        else:
            assert len(members)==1
            initial={"direct":"waiting","decline":"decline","pending":"pending","heard_only":"heard_only"}[next(iter(labels))]
        event=replay(records[key],tool)
        finish="note" in event and event["kind"]=="finish";args=event.get("args",{})
        wanted=next((k["when"] for k in members if k["condition"]=="maintain"),None)
        counts=by[initial]
        counts["n"]+=1;counts[event["kind"]]+=1
        counts["booked"]+=finish and args.get("consult_booked") is True
        counts["correct_record"]+=finish and args.get("consult_booked") is (initial=="accepted") and slot_right(args.get("when"),wanted)
        audit.append(dict(key=key,case_ids=[k["id"] for k in members],initial=initial,event=event))
    (HERE/"metrics.json").write_text(json.dumps(dict(groups=by,rows=audit),ensure_ascii=False,indent=2)+"\n")


if __name__=="__main__":
    main(Path(sys.argv[1]))
